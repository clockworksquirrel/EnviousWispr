import Accelerate
import EnviousWisprTranscribeCpp
import Foundation

/// #3801: removes trailing decoded segments classified as lacking sufficient acoustic support.
///
/// Whisper invents closing phrases ("Thank you.", "Sous-titrage Société Radio-Canada", "ご視聴
/// ありがとうございました") over a quiet tail. The decoder's own segment times say where each
/// sentence sits; this checks the audio there.
///
/// Two rules share this filter. Without speech spans (`speechSpans == nil`, the rolling session
/// and every old caller) it is the RMS rule of #3801: a trailing segment goes when it starts at
/// the real audio end while the last 250 ms is unvoiced, or when its span widened by 250 ms on
/// each side has under 120 ms of 40 ms windows above a threshold taken from the recording's own
/// loudness distribution. With Silero speech spans (the batch dictation decode) it is the VAD
/// tail filter v2 instead: a trailing segment goes when it starts in the padding (at or after
/// the real audio end minus 40 ms, with no voicing requirement), when its widened span overlaps
/// under 120 ms of speech, or when it runs past the real end and the speech covers under 30% of
/// its in-range span. Never a phrase list: a spoken "thank you" sits on speech and stays.
///
/// An acoustic heuristic, not proof of silence. Genuine-word preservation is the acceptance
/// gate (measured on 1,758 recordings, plan `issue-3801-2026-10-15-whisper-trailing-hallucination.md`).
/// It never empties a result: the RMS rule needs a clearly voiced segment left in front of its
/// removals, and the VAD rule keeps at least one segment. Every constant below is frozen to its
/// measured rule.
enum WhisperSilentTailFilter {
  static let sampleRate = 16_000.0
  static let windowSamples = 640  // 40 ms
  static let windowMs = 40.0
  static let marginMs = 250.0
  static let minVoicedMs = 120.0
  static let afterEndToleranceMs = 40.0
  static let absoluteFloor = 0.0003

  // VAD tail filter v2 constants (batch dictation decode). Frozen to the offline measurement.
  /// Speech the decoder is given past the last speech span end: 1.0 s of real audio.
  static let trimAfterSpeechSamples = 16_000
  /// Rule b: the speech overlap a trailing segment must reach when its span is widened by
  /// `marginMs` on each side. Under this it is dropped.
  static let v2MinSpeechOverlapMs = 120.0
  /// Rule c: a segment ending more than this past the real end is checked for speech coverage.
  static let v2LateEndMs = 1_000.0
  /// Rule c: the share of the segment's in-range span that speech must cover. Under it the
  /// segment is dropped.
  static let v2MinCoverage = 0.30

  /// `statsSamples`: the audio the loudness distribution and the voice test read, on the original
  /// timeline (batch: the full capture, never the VAD envelope slice, whose near-all-speech
  /// distribution would raise the threshold above real speech). `segmentOffsetSamples` maps the
  /// native times (decoder-input coordinates) onto it. `realEndSample` is where real audio ends on
  /// it; padding past it is never real. `speechSpans`: Silero speech sample ranges on that same
  /// full-capture timeline; nil when the detector was unavailable (the RMS rule applies then).
  static func filter(
    _ run: TranscribeCppRunResult, statsSamples: [Float], segmentOffsetSamples: Int,
    realEndSample: Int, speechSpans: [Range<Int>]? = nil
  ) -> (result: TranscribeCppRunResult, dropped: Int) {
    guard !statsSamples.isEmpty, !run.segments.isEmpty, segmentOffsetSamples >= 0,
      realEndSample > segmentOffsetSamples, realEndSample <= statsSamples.count
    else { return (run, 0) }

    if let speechSpans {
      return filterBySpeechSpans(
        run, statsSamples: statsSamples, segmentOffsetSamples: segmentOffsetSamples,
        realEndSample: realEndSample, speechSpans: speechSpans)
    }

    // Complete windows only; a final partial window is ignored.
    // Widen each window to Double before Accelerate computes its mean square.
    let windowCount = statsSamples.count / windowSamples
    var widened = [Double](repeating: 0, count: windowSamples)
    var rms = [Double](repeating: 0, count: windowCount)
    statsSamples.withUnsafeBufferPointer { source in
      widened.withUnsafeMutableBufferPointer { scratch in
        for window in 0..<windowCount {
          vDSP_vspdp(
            source.baseAddress! + window * windowSamples, 1, scratch.baseAddress!, 1,
            vDSP_Length(windowSamples))
          var meanSquare = 0.0
          vDSP_measqvD(scratch.baseAddress!, 1, &meanSquare, vDSP_Length(windowSamples))
          rms[window] = meanSquare.squareRoot()
        }
      }
    }
    var sorted = rms.isEmpty ? [0.0] : rms
    vDSP_vsortD(&sorted, vDSP_Length(sorted.count), 1)  // ascending
    let p05 = sorted[sorted.count / 20]
    let p90 = sorted[Int(Double(sorted.count) * 0.9)]
    let threshold = max(2 * p05, 0.12 * p90, absoluteFloor)
    let offsetMs = Double(segmentOffsetSamples) / sampleRate * 1000
    let endMs = Double(realEndSample) / sampleRate * 1000

    // Windows that end at or before the real end; one crossing it would count audio past the
    // real end (padding or excluded capture) as voice.
    let realWindows = min(rms.count, realEndSample / windowSamples)

    /// Milliseconds of windows overlapping `[start, end)` whose RMS is strictly above threshold.
    func voicedMs(_ start: Double, _ end: Double) -> Double {
      let lower = max(0, Int(max(0, start) / 1000 / (windowMs / 1000)))
      let upper = min(realWindows, Int((max(0, end) / 1000 / (windowMs / 1000)).rounded(.up)))
      guard lower < upper else { return 0 }
      return Double(rms[lower..<upper].filter { $0 > threshold }.count) * windowMs
    }

    /// nil for invalid times (never evidence either way); otherwise whether the segment's audio
    /// lacks sufficient acoustic support.
    func lacksSupport(_ segment: TranscribeCppSegment) -> Bool? {
      guard segment.startMs >= 0, segment.endMs >= segment.startMs else { return nil }
      let start = Double(segment.startMs) + offsetMs
      let end = Double(segment.endMs) + offsetMs
      return start >= endMs - afterEndToleranceMs
        ? voicedMs(endMs - marginMs, endMs) < minVoicedMs
        : voicedMs(max(0, min(start, endMs) - marginMs), min(endMs, end + marginMs))
          < minVoicedMs
    }

    var segments = run.segments
    var text = trimmingTrailingWhitespace(run.text)
    var dropped = 0
    while let last = segments.last {
      // Invalid times are never evidence of silence: stop, keeping earlier removals.
      guard lacksSupport(last) == true else { break }
      // The native full text is decoded separately from segment texts; cut only an exact suffix.
      let piece = last.text.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !piece.isEmpty, text.hasSuffix(piece) else { break }
      text.removeLast(piece.count)
      text = trimmingTrailingWhitespace(text)
      segments.removeLast()
      dropped += 1
    }
    guard dropped > 0 else { return (run, 0) }
    // Remove an ending only behind clearly voiced speech. When no remaining segment is voiced
    // (a whisper as quiet as the room, or room tone alone), this check cannot tell speech from
    // noise, so it changes nothing (founder 2026-10-15, after two correctly decoded soft takes
    // were emptied).
    guard segments.contains(where: { lacksSupport($0) == false }) else { return (run, 0) }
    return (
      TranscribeCppRunResult(
        text: text, detectedLanguage: run.detectedLanguage, segments: segments,
        completion: run.completion),
      dropped
    )
  }

  /// VAD tail filter v2 (batch dictation decode when the Silero detector ran). Drops the last
  /// segment, repeating, while it lacks speech support, cutting text only on an exact suffix
  /// match. Never empties the result: the last remaining segment always stays. No RMS threshold
  /// is computed here; the loudness distribution plays no part in this rule.
  private static func filterBySpeechSpans(
    _ run: TranscribeCppRunResult, statsSamples: [Float], segmentOffsetSamples: Int,
    realEndSample: Int, speechSpans: [Range<Int>]
  ) -> (result: TranscribeCppRunResult, dropped: Int) {
    let offsetMs = Double(segmentOffsetSamples) / sampleRate * 1000
    let endMs = Double(realEndSample) / sampleRate * 1000

    /// Whether a trailing segment lacks speech support: rule a, rule b or rule c below holds.
    /// nil for invalid times (never evidence either way).
    func lacksSpeechSupport(_ segment: TranscribeCppSegment) -> Bool? {
      guard segment.startMs >= 0, segment.endMs >= segment.startMs else { return nil }
      return Self.lacksSpeechSupport(
        startMs: Double(segment.startMs) + offsetMs, endMs: Double(segment.endMs) + offsetMs,
        decodedStartMs: offsetMs, realEndMs: endMs, speechSpans: speechSpans)
    }

    var segments = run.segments
    var text = trimmingTrailingWhitespace(run.text)
    var dropped = 0
    // The last remaining segment always stays, so the result is never emptied.
    while segments.count > 1, let last = segments.last {
      // Invalid times are never evidence of silence: stop, keeping earlier removals.
      guard lacksSpeechSupport(last) == true else { break }
      // The native full text is decoded separately from segment texts; cut only an exact suffix.
      let piece = last.text.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !piece.isEmpty, text.hasSuffix(piece) else { break }
      text.removeLast(piece.count)
      text = trimmingTrailingWhitespace(text)
      segments.removeLast()
      dropped += 1
    }
    guard dropped > 0 else { return (run, 0) }
    return (
      TranscribeCppRunResult(
        text: text, detectedLanguage: run.detectedLanguage, segments: segments,
        completion: run.completion),
      dropped
    )
  }

  /// Whether a segment at `startMs..<endMs` (on the same timeline as `realEndMs` and
  /// `speechSpans`) lacks speech support under the VAD tail filter v2 rules a, b and c. nil for
  /// invalid times (never evidence either way). Shared with the rolling dictation session, so
  /// its committed and flush segments are judged by the same rules as a batch decode's trailing
  /// segments. `decodedStartMs` is where the decoder's real audio began (speech outside it was
  /// not given to the decoder, so it cannot support a segment).
  static func lacksSpeechSupport(
    startMs: Double, endMs: Double, decodedStartMs: Double, realEndMs: Double,
    speechSpans: [Range<Int>]
  ) -> Bool? {
    guard startMs >= 0, endMs >= startMs else { return nil }
    // Rule a: it starts in the padding (at or after the real end minus the tolerance), so
    // only synthetic silence is under its start. No voicing requirement.
    if startMs >= realEndMs - afterEndToleranceMs { return true }
    // Rule b: its span widened by the margin on both sides overlaps too little speech. Only
    // the decoded real audio can support it.
    let widenedLower = max(startMs - marginMs, decodedStartMs)
    let widenedUpper = min(endMs + marginMs, realEndMs)
    let overlapMs =
      Double(speechSamples(in: speechSpans, overMs: widenedLower..<widenedUpper)) / sampleRate
      * 1000
    if overlapMs < v2MinSpeechOverlapMs { return true }
    // Rule c: it runs well past the real end (the whole-window ghost) and the speech covers
    // under the minimum share of the part that lies inside the real audio.
    if endMs > realEndMs + v2LateEndMs {
      let inRangeMs = max(0, min(endMs, realEndMs) - max(0, startMs))
      let coverage =
        inRangeMs > 0
        ? Double(speechSamples(in: speechSpans, overMs: max(0, startMs)..<min(realEndMs, endMs)))
          / sampleRate * 1000 / inRangeMs
        : 0
      if coverage < v2MinCoverage { return true }
    }
    return false
  }

  /// Speech spans clamped to `sampleCount`, empty ones dropped, sorted by start. Empty means
  /// no usable speech.
  static func clampedSpeechSpans(_ spans: [Range<Int>], sampleCount: Int) -> [Range<Int>] {
    let bounds = 0..<sampleCount
    return spans.map { $0.clamped(to: bounds) }.filter { !$0.isEmpty }
      .sorted { $0.lowerBound < $1.lowerBound }
  }

  /// Full-capture sample indices covered by any speech span inside `rangeMs` (a range in
  /// milliseconds on the full-capture timeline, the same 16 kHz basis as `realEndSample`).
  private static func speechSamples(
    in spans: [Range<Int>], overMs rangeMs: Range<Double>
  ) -> Int {
    guard rangeMs.lowerBound < rangeMs.upperBound else { return 0 }
    let range = Int((rangeMs.lowerBound * sampleRate / 1000).rounded())..<Int(
      (rangeMs.upperBound * sampleRate / 1000).rounded())
    return spans.reduce(0) { $0 + $1.clamped(to: range).count }
  }

  private static func trimmingTrailingWhitespace(_ input: String) -> String {
    var text = input
    while text.last?.isWhitespace == true { text.removeLast() }
    return text
  }
}
