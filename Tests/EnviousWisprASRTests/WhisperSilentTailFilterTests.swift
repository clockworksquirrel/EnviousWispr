import Foundation
import Testing

@testable import EnviousWisprASR
@testable import EnviousWisprTranscribeCpp

/// #3801: the trailing-segment acoustic check applied after every Whisper decode.
///
/// **What the user sees when this fails:** an invented "Thank you." (or a looping phrase) is
/// pasted after a dictation that ended in a pause, or a real final word they said is missing.
@Suite("Whisper silent-tail filter (#3801)", .tags(.productOutcome))
struct WhisperSilentTailFilterTests {

  // Levels are powers of two so window RMS values are exact.
  static let tone: Float = 1.0 / 1024  // room tone
  static let voice: Float = 1.0 / 32  // speech

  /// Builds audio from `(milliseconds, level)` parts; each part alternates +level/-level so a
  /// 40 ms window's RMS is exactly `level`.
  static func audio(_ parts: [(ms: Int, level: Float)]) -> [Float] {
    var samples: [Float] = []
    for part in parts {
      let count = part.ms * 16
      samples += (0..<count).map { $0 % 2 == 0 ? part.level : -part.level }
    }
    return samples
  }

  static func segment(_ startMs: Int64, _ endMs: Int64, _ text: String) -> TranscribeCppSegment {
    TranscribeCppSegment(startMs: startMs, endMs: endMs, text: text)
  }

  static func run(_ segments: [TranscribeCppSegment], language: String? = "en")
    -> TranscribeCppRunResult
  {
    TranscribeCppRunResult(
      text: segments.map(\.text).joined(separator: " "), detectedLanguage: language,
      segments: segments)
  }

  static func filter(
    _ run: TranscribeCppRunResult, _ samples: [Float], offset: Int = 0, realEnd: Int? = nil,
    speechSpans: [Range<Int>]? = nil
  ) -> (result: TranscribeCppRunResult, dropped: Int) {
    WhisperSilentTailFilter.filter(
      run, statsSamples: samples, segmentOffsetSamples: offset,
      realEndSample: realEnd ?? samples.count, speechSpans: speechSpans)
  }

  /// 1 s room tone, 1.5 s speech, 1.5 s room tone.
  static let speechThenPause = audio([(1000, tone), (1500, voice), (1500, tone)])
  static let spoken = segment(1000, 2500, "Let's ship on Friday.")

  // MARK: - Removal

  @Test("an invented sentence over the trailing pause is removed and the real sentence kept")
  func silentTrailingSegmentRemoved() throws {
    let input = Self.run([Self.spoken, Self.segment(3000, 4000, "Thank you.")], language: "fr")
    let (result, dropped) = Self.filter(input, Self.speechThenPause)
    #expect(dropped == 1)
    #expect(result.text == "Let's ship on Friday.")
    #expect(result.segments == [Self.spoken])
    #expect(result.detectedLanguage == "fr")
  }

  @Test("#5414: a shortened copy of an incomplete run never reads as complete")
  func completionSurvivesRemoval() {
    let cut = TranscribeCppRunResult(
      text: "Let's ship on Friday. Thank you.", detectedLanguage: "en",
      segments: [Self.spoken, Self.segment(3000, 4000, "Thank you.")], completion: .repetition)
    let (result, dropped) = Self.filter(cut, Self.speechThenPause)
    #expect(dropped == 1)
    #expect(result.completion == .repetition)
  }

  @Test(
    "the after-end safeguard starts exactly 40 ms before the real end",
    arguments: [(Int64(3959), 0), (Int64(3960), 1)])
  func afterEndSegmentRemoved(startMs: Int64, expectedDropped: Int) {
    // A 120 ms voiced burst at 3680-3800 ms: three windows inside the ordinary widened span
    // (keeps), only two inside the after-end branch's last 250 ms (removes).
    let samples = Self.audio([
      (1000, Self.tone), (1500, Self.voice), (1180, Self.tone), (120, Self.voice), (200, Self.tone),
    ])
    let input = Self.run([Self.spoken, Self.segment(startMs, 6000, "Thank you.")])
    let (result, dropped) = Self.filter(input, samples)
    #expect(dropped == expectedDropped)
    #expect(result.text == (expectedDropped == 0 ? input.text : "Let's ship on Friday."))
    #expect(result.segments == (expectedDropped == 0 ? input.segments : [Self.spoken]))
  }

  @Test("a runaway loop of trailing inventions is removed segment by segment")
  func runawayLoopRemoved() {
    let loop = (0..<4).map { Self.segment(3000 + Int64($0) * 200, 3200 + Int64($0) * 200, "2019") }
    let (result, dropped) = Self.filter(Self.run([Self.spoken] + loop), Self.speechThenPause)
    #expect(dropped == 4)
    #expect(result.text == "Let's ship on Friday.")
    #expect(result.segments == [Self.spoken])
  }

  @Test("a recording with no clearly voiced segment is never emptied")
  func neverEmptiesAResult() {
    // Room tone alone and a whisper as quiet as the room look the same here, so nothing is
    // removed: a correctly heard soft whisper must never vanish (#3801 founder takes).
    let samples = Self.audio([(3000, Self.tone)])
    let input = Self.run([Self.segment(0, 1500, "This is me speaking"), Self.segment(1500, 3000, "very softly.")])
    let (result, dropped) = Self.filter(input, samples)
    #expect(dropped == 0)
    #expect(result == input)
  }

  @Test("digital silence after speech is treated as silence")
  func digitalZeroTail() {
    let samples = Self.audio([(1000, 0), (1500, Self.voice), (1500, 0)])
    let (result, dropped) = Self.filter(
      Self.run([Self.spoken, Self.segment(3000, 4000, "Thank you.")]), samples)
    #expect(dropped == 1)
    #expect(result.text == "Let's ship on Friday.")
  }

  // MARK: - Keeping real speech

  @Test("a spoken final sentence on voice is kept")
  func voicedTrailingSegmentKept() {
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (1000, Self.voice)])
    let input = Self.run([Self.spoken, Self.segment(2500, 3500, "Thank you.")])
    let (result, dropped) = Self.filter(input, samples)
    #expect(dropped == 0)
    #expect(result == input)
  }

  @Test("voice within 250 ms outside a segment's estimated span keeps it")
  func marginKeepsEarlyEndedTimestamp() {
    // Speech runs to 2650 ms; the final segment's estimate starts at 2800 ms over room tone.
    let samples = Self.audio([(1000, Self.tone), (1650, Self.voice), (1350, Self.tone)])
    let input = Self.run([Self.spoken, Self.segment(2800, 4000, "and left.")])
    #expect(Self.filter(input, samples).dropped == 0)
  }

  @Test("an after-end sentence is kept when the last 250 ms of real audio is voiced")
  func afterEndKeptWhenEndVoiced() {
    let samples = Self.audio([(1000, Self.tone), (3000, Self.voice)])
    let input = Self.run([Self.spoken, Self.segment(3990, 5000, "yes.")])
    #expect(Self.filter(input, samples).dropped == 0)
  }

  @Test("a quiet speaker's final sentence is judged against their own level")
  func quietRecordingKept() {
    let scale: Float = 1.0 / 16
    let samples = Self.audio([
      (1000, Self.tone * scale), (1500, Self.voice * scale), (1000, Self.voice * scale),
    ])
    let input = Self.run([Self.spoken, Self.segment(2500, 3500, "no.")])
    #expect(Self.filter(input, samples).dropped == 0)
  }

  @Test("a silent segment before a voiced final segment is never touched")
  func nonTrailingSilentUntouched() {
    let input = Self.run([Self.segment(0, 1000, "Okay."), Self.spoken])
    #expect(Self.filter(input, Self.speechThenPause).dropped == 0)
  }

  // MARK: - Voiced-time cutoff

  @Test(
    "under 120 ms of voice in the widened span removes; 120 ms keeps",
    arguments: [(80, 1), (120, 0)])
  func voicedCutoff(voicedMs: Int, expectedDropped: Int) {
    // Speech ends at 2500 ms; a short voiced burst of `voicedMs` starts at 3520 ms (a 40 ms
    // window boundary, so it fills exactly voicedMs / 40 windows) inside the final segment's
    // span, far from the speech.
    let samples = Self.audio([
      (1000, Self.tone), (1500, Self.voice), (1020, Self.tone), (voicedMs, Self.voice),
      (1500 - voicedMs, Self.tone),
    ])
    let input = Self.run([Self.spoken, Self.segment(3200, 4000, "Thank you.")])
    #expect(Self.filter(input, samples).dropped == expectedDropped)
  }

  @Test(
    "a window exactly at the threshold does not count as voice; one above it does",
    arguments: [(Float(2), 1), (Float(3), 0)])
  func strictThresholdComparison(multipleOfTone: Float, expectedDropped: Int) {
    // Speech at 8 x tone keeps 0.12 x p90 (0.96 x tone) below 2 x p05, so the threshold is
    // exactly 2 x tone. The final segment sits on audio at `multipleOfTone` x tone.
    let speech = Self.tone * 8
    let samples = Self.audio([
      (1000, Self.tone), (1500, speech), (500, Self.tone), (1000, Self.tone * multipleOfTone),
    ])
    let input = Self.run([Self.spoken, Self.segment(3200, 4000, "Thank you.")])
    #expect(Self.filter(input, samples).dropped == expectedDropped)
  }

  // MARK: - Stopping conditions

  @Test("a segment whose text is not the text's suffix stops removal; earlier removals stand")
  func suffixMismatchStops() {
    // Sits on room tone (so only the suffix check can stop it); the text says "bye." not "Bye.".
    let mismatched = Self.segment(3000, 3100, "Bye.")
    let invented = Self.segment(3200, 4000, "Thank you.")
    let input = TranscribeCppRunResult(
      text: "Let's ship on Friday. Bye bye. Thank you.", detectedLanguage: "en",
      segments: [Self.spoken, mismatched, invented])
    let (result, dropped) = Self.filter(input, Self.speechThenPause)
    #expect(dropped == 1)
    #expect(result.text == "Let's ship on Friday. Bye bye.")
    #expect(result.segments == [Self.spoken, mismatched])
  }

  @Test(
    "invalid segment times stop removal; earlier removals stand",
    arguments: [(Int64(-1), Int64(3000)), (Int64(3000), Int64(2900))])
  func invalidTimesStop(startMs: Int64, endMs: Int64) {
    let invalid = Self.segment(startMs, endMs, "Hm.")
    let invented = Self.segment(3200, 4000, "Thank you.")
    let (result, dropped) = Self.filter(
      Self.run([Self.spoken, invalid, invented]), Self.speechThenPause)
    #expect(dropped == 1)
    #expect(result.segments == [Self.spoken, invalid])
    #expect(result.text == "Let's ship on Friday. Hm.")
  }

  @Test("no segments or no audio returns the input unchanged")
  func emptyInputsUnchanged() {
    let empty = TranscribeCppRunResult(text: "", detectedLanguage: nil, segments: [])
    #expect(Self.filter(empty, Self.speechThenPause).dropped == 0)
    let input = Self.run([Self.segment(0, 1000, "Thank you.")])
    #expect(Self.filter(input, []).result == input)
  }

  // MARK: - Timeline

  @Test("segment times are mapped through the envelope offset onto the full capture")
  func offsetMapsOntoFullCapture() {
    // Decoder input starts 1000 ms into the capture (the VAD envelope), so native times are
    // relative to it. Statistics still cover the full capture, room tone included.
    let input = Self.run([
      Self.segment(0, 1500, "Let's ship on Friday."), Self.segment(2000, 3000, "Thank you."),
    ])
    let (result, dropped) = Self.filter(
      input, Self.speechThenPause, offset: 16_000, realEnd: Self.speechThenPause.count)
    #expect(dropped == 1)
    #expect(result.text == "Let's ship on Friday.")
  }

  @Test("audio past the real end never counts as voice")
  func realEndBeforeCaptureEnd() {
    // Real audio ends at 4000 ms; 1 s of loud samples follows on the same buffer.
    let samples = Self.speechThenPause + Self.audio([(1000, Self.voice)])
    let input = Self.run([Self.spoken, Self.segment(3000, 4000, "Thank you.")])
    let (_, dropped) = Self.filter(input, samples, realEnd: Self.speechThenPause.count)
    #expect(dropped == 1)
  }

  @Test("a window crossing an unaligned real end never counts as voice")
  func windowCrossingRealEndIgnored() {
    // Real end at 4010 ms: room tone to 3920, voice 3920-4000 (two windows), room tone to 4010,
    // then loud audio past the real end. The 4000-4040 window crosses the real end; counting it
    // would reach 120 ms and keep the invented sentence.
    let samples = Self.audio([
      (1000, Self.tone), (1500, Self.voice), (1420, Self.tone), (80, Self.voice), (10, Self.tone),
      (990, Self.voice),
    ])
    let input = Self.run([Self.spoken, Self.segment(4000, 5000, "Thank you.")])
    let (result, dropped) = Self.filter(input, samples, realEnd: 4010 * 16)
    #expect(dropped == 1)
    #expect(result.text == "Let's ship on Friday.")
  }

  @Test("a trailing partial window cannot supply the third voiced window")
  func partialWindowIgnored() {
    // Two complete voiced windows (80 ms) end the complete-window audio; 300 loud samples after
    // them never form a window. Counting that partial window would reach 120 ms and keep it.
    let samples =
      Self.audio([(1000, Self.tone), (1500, Self.voice), (1420, Self.tone), (80, Self.voice)])
      + [Float](repeating: Self.voice, count: 300)
    let (result, dropped) = Self.filter(
      Self.run([Self.spoken, Self.segment(3000, 4018, "Thank you.")]), samples)
    #expect(dropped == 1)
    #expect(result.text == "Let's ship on Friday.")
    #expect(result.segments == [Self.spoken])
  }

  // MARK: - VAD tail filter v2 (Silero speech spans)

  /// 4 s capture: 1 s room tone, 1.5 s speech (1000-2500 ms), 1.5 s room tone. The speech span
  /// the fake detector reports covers the speech only, on the full-capture timeline.
  static let vadSpans: [Range<Int>] = [16_000..<40_000]

  @Test("v2 rule a: a segment starting at or after the real end minus 40 ms is dropped on loud audio")
  func v2RuleAStartsInPadding() {
    // The audio under the invented segment is LOUD (voice level) and the last 250 ms is voiced,
    // with speech spans reaching the real end, so rule b passes and only the start decides.
    // The RMS rule would keep it; rule a has no voicing requirement.
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (1500, Self.voice)])
    let spans: [Range<Int>] = [16_000..<40_000, 40_000..<64_000]
    let input = Self.run([Self.spoken, Self.segment(3959, 5000, "Thank you.")])
    let kept = Self.filter(input, samples, speechSpans: spans)
    #expect(kept.dropped == 0, "3959 ms is just before the real end minus 40 ms")
    let dropped = Self.filter(
      Self.run([Self.spoken, Self.segment(3960, 5000, "Thank you.")]), samples,
      speechSpans: spans)
    #expect(dropped.dropped == 1)
    #expect(dropped.result.text == "Let's ship on Friday.")
    #expect(dropped.result.segments == [Self.spoken])
    // A segment starting in the padding and ending inside the real audio is still dropped.
    let late = Self.filter(
      Self.run([Self.spoken, Self.segment(3960, 3990, "Thank you.")]), samples,
      speechSpans: spans)
    #expect(late.dropped == 1)
    #expect(late.result.text == "Let's ship on Friday.")
  }

  @Test("v2 rule b: under 120 ms of speech in the widened span drops, 120 ms keeps")
  func v2RuleBWidenedOverlap() {
    // Real audio ends at 5000 ms; speech is 1000-2500 ms. The final segment starts at 2690 ms:
    // its span widened 250 ms reaches back to 2440 ms, so 60 ms of speech, under 120 ms.
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (2500, Self.tone)])
    let below = Self.run([Self.spoken, Self.segment(2690, 3500, "Thank you.")])
    let dropped = Self.filter(below, samples, speechSpans: Self.vadSpans)
    #expect(dropped.dropped == 1)
    #expect(dropped.result.text == "Let's ship on Friday.")
    #expect(dropped.result.segments == [Self.spoken])
    // At 2630 ms the widened span reaches 2380 ms: exactly 120 ms of speech, kept.
    let atThreshold = Self.run([Self.spoken, Self.segment(2630, 3500, "Thank you.")])
    let kept = Self.filter(atThreshold, samples, speechSpans: Self.vadSpans)
    #expect(kept.dropped == 0)
    #expect(kept.result == atThreshold)
    // A segment inside the real audio with no speech span near it is dropped even when voiced
    // audio sits under it (the RMS rule alone would keep a voiced segment at the end).
    let voicedTail = Self.audio([(1000, Self.tone), (1500, Self.voice), (1500, Self.voice)])
    let insideRealAudio = Self.run([Self.spoken, Self.segment(2900, 3900, "Thank you.")])
    #expect(Self.filter(insideRealAudio, voicedTail, speechSpans: Self.vadSpans).dropped == 1)
  }

  @Test("v2 rule c: a segment ending over 1 s past the real end with under 30% coverage drops")
  func v2RuleCWholeWindowGhost() {
    // Real audio ends at 30 s; a segment 25.00 -> 41.50 s starts before the real end (so rule a
    // does not apply) and ends 11.5 s past it. Its in-range span is 5.0 s; the speech at
    // 25.2-25.8 s covers 0.6 s, 12%, under 30%: dropped, while rule b passes (600 ms overlap).
    let ghostAudio = Self.audio([(1000, Self.tone), (1500, Self.voice), (27_500, Self.tone)])
    let ghostSpans: [Range<Int>] = [16_000..<40_000, 403_200..<412_800]
    let ghost = Self.run([Self.spoken, Self.segment(25_000, 41_500, "Thank you.")])
    let dropped = Self.filter(ghost, ghostAudio, speechSpans: ghostSpans)
    #expect(dropped.dropped == 1)
    #expect(dropped.result.text == "Let's ship on Friday.")
    #expect(dropped.result.segments == [Self.spoken])
    // Real end 30 s and a 30.00 -> 59.98 s whole-window ghost: rule a catches its start.
    let zeroSpans: [Range<Int>] = [16_000..<40_000]
    let zero = Self.run([Self.spoken, Self.segment(30_000, 59_980, "Thank you.")])
    #expect(Self.filter(zero, ghostAudio, speechSpans: zeroSpans).dropped == 1)

    // Real end 40 s: a segment 30.00 -> 41.50 s ends 1.5 s past the real end. Its in-range span
    // is 10.0 s; speech 30.2-30.8 s covers 0.6 s, 6%, under 30%: dropped even with 600 ms of
    // speech inside the widened span (rule b holds, rule c fires).
    let late = Self.audio([(1000, Self.tone), (1500, Self.voice), (27_500, Self.tone), (10_000, Self.tone)])
    let lowSpans: [Range<Int>] = [16_000..<40_000, 483_200..<492_800]
    let low = Self.run([Self.spoken, Self.segment(30_000, 41_500, "Thank you.")])
    let lowResult = Self.filter(low, late, speechSpans: lowSpans)
    #expect(lowResult.dropped == 1)
    #expect(lowResult.result.text == "Let's ship on Friday.")

    // Same segment, speech 30.0-33.2 s: 3.2 s of the 10.0 s in-range span, 32%, 30%+: kept.
    let highSpans: [Range<Int>] = [16_000..<40_000, 480_000..<531_200]
    let high = Self.run([Self.spoken, Self.segment(30_000, 41_500, "Thank you.")])
    #expect(Self.filter(high, late, speechSpans: highSpans).dropped == 0)

    // Exactly 30% coverage keeps it: 30.0-33.0 s of the 30.0-40.0 s in-range span.
    let exactSpans: [Range<Int>] = [16_000..<40_000, 480_000..<528_000]
    #expect(Self.filter(high, late, speechSpans: exactSpans).dropped == 0)

    // Ending exactly 1.0 s past the real end is not over the threshold: kept.
    let boundary = Self.run([Self.spoken, Self.segment(30_000, 41_000, "Thank you.")])
    #expect(Self.filter(boundary, late, speechSpans: lowSpans).dropped == 0)
  }

  @Test("v2: a spoken thank you inside the real audio covered by speech is kept")
  func v2GenuineSpokenThankYouKept() {
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (1500, Self.tone)])
    // Segment 2600-3400 ms sits after the earlier sentence with 1.8 s cover from the span
    // 1000-3400 ms; the segment ends before the real end (4000 ms).
    let input = Self.run([Self.spoken, Self.segment(2600, 3400, "Thank you.")])
    let spans: [Range<Int>] = [16_000..<54_400]
    let kept = Self.filter(input, samples, speechSpans: spans)
    #expect(kept.dropped == 0)
    #expect(kept.result == input)
    #expect(kept.result.text == "Let's ship on Friday. Thank you.")
  }

  @Test("v2 never empties: a single segment or all matching segments keep one")
  func v2NeverEmpties() {
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (1500, Self.tone)])
    let spans: [Range<Int>] = [16_000..<40_000]
    // One segment that rule a would drop: kept because nothing may be emptied.
    let single = Self.run([Self.segment(3961, 5000, "Thank you.")])
    let keptSingle = Self.filter(single, samples, speechSpans: spans)
    #expect(keptSingle.dropped == 0)
    #expect(keptSingle.result == single)
    // Two inventions after real speech: both go, because the guard stops before the last
    // remaining segment (real speech), so the result is never emptied.
    let two = Self.run([
      Self.spoken, Self.segment(3961, 4500, "Thank you."), Self.segment(4501, 4800, "Thank you."),
    ])
    let result = Self.filter(two, samples, speechSpans: spans)
    #expect(result.dropped == 2)
    #expect(result.result.segments == [Self.spoken])
    #expect(result.result.text == "Let's ship on Friday.")
    // Two inventions and nothing else: the last remaining one stays with its text.
    let only = Self.run([
      Self.segment(3961, 4500, "Thank you."), Self.segment(4501, 4800, "Thank you."),
    ])
    let onlyResult = Self.filter(only, samples, speechSpans: spans)
    #expect(onlyResult.dropped == 1)
    #expect(onlyResult.result.segments == [Self.segment(3961, 4500, "Thank you.")])
    #expect(onlyResult.result.text == "Thank you.")
  }

  @Test("v2 exact suffix mismatch keeps the segment, and invalid times stop removal")
  func v2SuffixMismatchAndInvalidTimes() {
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (1500, Self.tone)])
    let spans: [Range<Int>] = [16_000..<40_000]
    // Text says "Bye bye." but the suffix is "Thank you.": the segment stays untouched.
    let mismatch = TranscribeCppRunResult(
      text: "Let's ship on Friday. Bye bye.", detectedLanguage: "en",
      segments: [Self.spoken, Self.segment(4200, 4700, "Thank you.")])
    let mismatchResult = Self.filter(mismatch, samples, speechSpans: spans)
    #expect(mismatchResult.dropped == 0)
    #expect(mismatchResult.result == mismatch)
    // Invalid times stop removal even when the segment starts in the padding.
    let invalid = Self.run([Self.spoken, Self.segment(3000, 2900, "Thank you.")])
    #expect(Self.filter(invalid, samples, speechSpans: spans).dropped == 0)
  }

  @Test("v2 maps segment times through the offset and clamps speech spans to the real end")
  func v2OffsetAndRealEnd() {
    // Decoder input starts 1000 ms in (offset 16_000). Native 1300-2800 ms is 2300-3800 ms on
    // the capture: its widened span 2050-4050 ms overlaps 450 ms of the span 1000-2500 ms, so
    // it stays. Native 3561-4000 ms starts 40 ms before the 4000 ms real end (kept boundary).
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (1500, Self.tone)])
    let spans: [Range<Int>] = [16_000..<40_000]
    let kept = Self.run([Self.segment(0, 1500, "Let's ship on Friday."), Self.segment(1300, 2800, "and done.")])
    #expect(Self.filter(kept, samples, offset: 16_000, speechSpans: spans).dropped == 0)
    let invented = Self.run([Self.segment(0, 1500, "Let's ship on Friday."), Self.segment(3561, 4900, "Thank you.")])
    let dropped = Self.filter(invented, samples, offset: 16_000, speechSpans: spans)
    #expect(dropped.dropped == 1)
    #expect(dropped.result.text == "Let's ship on Friday.")
  }

  @Test("v2 rule b: speech past the decoded real end cannot support a trailing segment")
  func v2RuleBExcludedSpeechDoesNotCount() {
    // Decoded real audio ends at 4000 ms. The final segment 1800..<1900 ms is widened to
    // 1550..<2150 ms: 100 ms of speech inside the real audio (1600..<1700) plus 200 ms of
    // speech AFTER the real end (4000..<4200) that straddles the widened end. Only the 100 ms
    // inside the decoded real audio counts, under 120 ms, so the segment is dropped. Counting
    // excluded speech would have kept it (300 ms). The segment ends 2100 ms before the real
    // end, so rules a and c do not fire.
    let samples = Self.audio([(1000, Self.tone), (1500, Self.voice), (1500, Self.tone)])
    let spans: [Range<Int>] = [25_600..<27_200, 64_000..<67_200]
    let input = Self.run([Self.spoken, Self.segment(1800, 1900, "Thank you.")])
    let result = Self.filter(input, samples, realEnd: 64_000, speechSpans: spans)
    #expect(result.dropped == 1)
    #expect(result.result.text == "Let's ship on Friday.")
    // Same segment with 120 ms of speech inside the decoded real audio is kept.
    let inRangeSpans: [Range<Int>] = [25_600..<28_000, 64_000..<67_200]
    #expect(
      Self.filter(
        Self.run([Self.spoken, Self.segment(1800, 1900, "Thank you.")]), samples,
        realEnd: 64_000, speechSpans: inRangeSpans
      ).dropped == 0)
  }
}
