import CryptoKit
import EnviousWisprAudio
import EnviousWisprCore
import Foundation
import Testing
import os

@testable import EnviousWisprASR
@testable import EnviousWisprTranscribeCpp

/// #3801 measurement harness: replays archived dictations through the real transcribe.cpp
/// session and model, once per input-shaping arm, and writes one JSON line per decode.
/// Runs only when `TEST_RUNNER_EW_TAIL_MANIFEST` names a manifest; otherwise it is disabled.
///
/// Manifest: JSON array of `{"id", "path", "language"}`; `path` is 16 kHz mono 16-bit PCM WAV.
/// Optional: `TEST_RUNNER_EW_TAIL_ARMS` (comma list), `TEST_RUNNER_EW_TAIL_REPS` (default 3),
/// `TEST_RUNNER_EW_TAIL_MODEL` (default: the app's installed turbo Q8_0 GGUF),
/// `TEST_RUNNER_EW_TAIL_OUT` (default: beside the manifest).
///
/// #4254 chunk 4: arm `meeting` runs each clip's ORIGINAL samples through production
/// `MeetingWhisperEngine.transcribe` (`meetingDecode`: pinned bundled Silero from a fixture
/// bundle, grouped decode, tail filter, binding, provenance) on the executor. With it the model
/// must be the approved turbo Q8_0 by digest, a 30 s zeros control must be confirmed silence
/// with no native call, and `TEST_RUNNER_EW_TAIL_REFERENCES` (jsonl of `{"id", "reference"}`)
/// feeds the ordered-diff report written to `TEST_RUNNER_EW_TAIL_DIFFS`.
///
/// Ghost-tail replay arms: `dictation` drives the production batch dictation path
/// (`TranscribeCppWhisperBackend.transcribe` with the injected bundled Silero detector: trim to
/// the last speech span plus 1.0 s, VAD tail filter v2); `dictation_before` is the same path with
/// a detector that always throws, so the backend fails open to the untrimmed decode and the RMS
/// tail rule. Each builds its own shared backend once per run; neither requires the meeting
/// arm's digest nor builds the meeting engine.
private enum TailReplayConfig {
  static let env = ProcessInfo.processInfo.environment
  static var manifestPath: String? { env["EW_TAIL_MANIFEST"] }
  static var isConfigured: Bool {
    manifestPath.map { FileManager.default.fileExists(atPath: $0) } ?? false
  }
  static var arms: [String] {
    (env["EW_TAIL_ARMS"] ?? "zeros500,nopad,noise500").split(separator: ",").map(String.init)
  }
  static var reps: Int { Int(env["EW_TAIL_REPS"] ?? "") ?? 3 }
  static var modelPath: String {
    env["EW_TAIL_MODEL"]
      ?? FileManager.default.homeDirectoryForCurrentUser
      .appending(
        path:
          "Library/Application Support/EnviousWispr/Models/whisper-gguf/whisper-large-v3-turbo-Q8_0.gguf"
      )
      .path
  }
  /// #3801 C3: a saved `filtered`-arm JSONL whose native results are re-filtered without decoding.
  static var refilterPath: String? { env["EW_TAIL_REFILTER"] }
  static var isRefilterConfigured: Bool {
    isConfigured && (refilterPath.map { FileManager.default.fileExists(atPath: $0) } ?? false)
  }
  static var outPath: String { env["EW_TAIL_OUT"] ?? (manifestPath ?? "/tmp/x") + ".results.jsonl" }
  static var referencesPath: String? { env["EW_TAIL_REFERENCES"] }
  /// #4254: a saved replay.jsonl to rescore offline with the current comparator (no decoding).
  static var rescorePath: String? { env["EW_TAIL_RESCORE"] }
  static var isRescoreConfigured: Bool {
    isConfigured && (rescorePath.map { FileManager.default.fileExists(atPath: $0) } ?? false)
  }
  static var diffsPath: String { env["EW_TAIL_DIFFS"] ?? outPath + ".diffs.json" }
  /// Ghost-tail span audit: optional JSONL of the app detector's spans per clip (`id`, `spans`,
  /// `durationSamples`) written when the `dictation` arm runs, so the report can compare the
  /// app detector's span ends with transcribe.cpp's.
  static var spansOutPath: String? { env["EW_TAIL_SPANS_OUT"] }
  /// Ghost-tail span audit only (no model, no decode): with `EW_TAIL_SPANS_ONLY=1` the
  /// `spanAudit` test runs the app detector on every manifest clip and writes it to
  /// `EW_TAIL_SPANS_OUT`.
  static var spansOnly: Bool { env["EW_TAIL_SPANS_ONLY"] == "1" }
  /// Rolling arm pacing: the loop cadence in milliseconds (live: 1000). The provider reveals
  /// one 1 s block per pull, so a short cadence replays the same one-decode-per-second-of-audio
  /// sequence without waiting real seconds.
  static var rollingCadenceMs: Int {
    Int(env["EW_TAIL_ROLLING_CADENCE_MS"] ?? "") ?? (rollingRealtime ? 1000 : 5)
  }
  /// Real-time pacing: the provider reveals audio by wall-clock elapsed time (16 kHz) and the
  /// loop runs at the live 1 s cadence, so the replay pulls audio at the live loop's real
  /// intervals (sleep overshoot and decode time included). Slow: one clip takes its duration.
  static var rollingRealtime: Bool { env["EW_TAIL_ROLLING_REALTIME"] == "1" }
  /// Optional fixed new-audio block for pacing experiments (nil: live-faithful cadence plus
  /// measured decode time, or wall-clock time under `rollingRealtime`).
  static var rollingFixedChunk: Int? { Int(env["EW_TAIL_ROLLING_FIXED_CHUNK"] ?? "") }
  /// The approved #3705 turbo Q8_0 (the real-boundary fixture's identity).
  static let turboDigest = "b2e30cc286bc9f3aba4db9099fc7403543497c05ce7100d0d83091ddfd25a183"
  static let repoRoot = URL(filePath: #filePath).deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()
}

/// The pinned Silero asset through its production loader, from a temporary bundle holding a
/// link to the checked-in model (the real-boundary suite's fixture shape).
private func pinnedVADBundle() throws -> Bundle {
  let model = TailReplayConfig.repoRoot.appending(
    path: "Sources/EnviousWispr/Resources/VAD/\(MeetingSpeechDetector.modelVersion).mlmodelc")
  try #require(FileManager.default.fileExists(atPath: model.path), "pinned VAD model missing")
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(
    "TailReplayVAD-\(UUID().uuidString)")
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  try FileManager.default.createSymbolicLink(
    at: root.appendingPathComponent("\(MeetingSpeechDetector.modelVersion).mlmodelc"),
    withDestinationURL: model)
  return try #require(Bundle(path: root.path))
}

/// The live executor driver, counting native transcribe entries; with `EW_TAIL_TRACE` set it
/// also keeps each native input's sha256, count and language and the raw native result (before
/// production filtering), for attribution of a single clip.
private struct CountingReplayDriver: WhisperExecutorDriving {
  typealias Handle = TranscribeCppExecutor.ModelHandle
  let live = LiveWhisperExecutorDriver()
  let entries = OSAllocatedUnfairLock(initialState: 0)
  /// Duration of the most recent native decode, read by the rolling arm's progressive provider.
  let lastDecodeSeconds = OSAllocatedUnfairLock(initialState: 0.0)
  /// JSON lines, one per native call (Data is Sendable; dictionaries of Any are not).
  let traces = OSAllocatedUnfairLock(initialState: [Data]())

  func load(modelPath: String, lane: TranscribeCppExecutor.Lane) async throws -> Handle {
    try await live.load(modelPath: modelPath, lane: lane)
  }
  func detectLanguage(_ handle: Handle, samples: [Float], lane: TranscribeCppExecutor.Lane)
    async throws -> TranscribeCppLanguageObservation
  {
    try await live.detectLanguage(handle, samples: samples, lane: lane)
  }
  func transcribe(
    _ handle: Handle, samples: [Float], language: String?, lane: TranscribeCppExecutor.Lane,
    onInferenceEntered: (@Sendable () -> Void)?, onProgress: (@Sendable (Int64, Int64) -> Void)?
  ) async throws -> TranscribeCppRunResult {
    entries.withLock { $0 += 1 }
    let started = ContinuousClock.now
    let result = try await live.transcribe(
      handle, samples: samples, language: language, lane: lane,
      onInferenceEntered: onInferenceEntered, onProgress: onProgress)
    let seconds = Double((ContinuousClock.now - started) / .microseconds(1)) / 1_000_000
    lastDecodeSeconds.withLock { $0 = seconds }
    if TailReplayConfig.env["EW_TAIL_TRACE"] != nil {
      let line = try JSONSerialization.data(withJSONObject: [
        "inputSha256": replaySHA(samples), "inputSamples": samples.count,
        "language": language as Any, "rawText": result.text,
        "rawSegments": result.segments.map { ["t0": $0.startMs, "t1": $0.endMs, "text": $0.text] },
      ])
      traces.withLock { $0.append(line) }
    }
    return result
  }
  func waitForDrain(_ handle: Handle) async { await live.waitForDrain(handle) }
  func unload(_ handle: Handle) async { await live.unload(handle) }
  func awaitSettled(openedOn lane: TranscribeCppExecutor.Lane) async -> Int {
    await live.awaitSettled(openedOn: lane)
  }
}

private struct ReplayDetectorError: Error {}

/// Progressive audio for the rolling arm, matching how the live app's `streamingPCM` grows
/// between two loop pulls. The live loop sleeps its 1 s cadence, pulls, decodes, and only then
/// sleeps again, so consecutive pulls are one cadence plus the previous decode's duration
/// apart. Each pull here reveals that much audio: the first pull reveals the first cadence
/// second, and every later pull reveals one cadence second plus the duration of the decode
/// that just ran (measured by the driver). Revealing is tied to the pull, not to wall time, so
/// a short test cadence replays the same decode sequence without waiting real seconds. The
/// last pull is capped at the clip end; a final block under the loop's 1 s new-audio gate is
/// left to finalize, exactly as live.
private final class RollingAudio: @unchecked Sendable {
  static let sampleRate = 16_000
  private let lock = NSLock()
  private let samples: [Float]
  private let decodeSeconds: @Sendable () -> Double
  private let fixedChunk: Int?
  private let realtime: Bool
  private let started: ContinuousClock.Instant
  private var revealed = 0
  private var pulls = 0
  private var lastDecodeMark = 0
  private var fullRevealTotal = 0
  init(
    _ samples: [Float], fixedChunk: Int? = nil, realtime: Bool = false,
    decodeSeconds: @escaping @Sendable () -> Double
  ) {
    self.samples = samples
    self.fixedChunk = fixedChunk
    self.realtime = realtime
    self.decodeSeconds = decodeSeconds
    self.started = ContinuousClock.now
  }
  var provider: @Sendable () async -> (samples: [Float], count: Int) {
    { [self] in
      lock.withLock {
        if realtime {
          let elapsed = Double((ContinuousClock.now - started) / .microseconds(1)) / 1_000_000
          revealed = min(samples.count, max(revealed, Int(elapsed * Double(Self.sampleRate))))
        } else {
          let delta =
            pulls == 0
            ? Self.sampleRate
            : (fixedChunk
              ?? Self.sampleRate + Int((decodeSeconds() * Double(Self.sampleRate)).rounded()))
          revealed = min(samples.count, revealed + delta)
        }
        pulls += 1
        if revealed - lastDecodeMark >= Self.sampleRate {
          fullRevealTotal += 1
          lastDecodeMark = revealed
        }
        return (Array(samples[0..<revealed]), revealed)
      }
    }
  }
  var isComplete: Bool { lock.withLock { revealed >= samples.count } }
  var fullReveals: Int { lock.withLock { fullRevealTotal } }
}

/// Live dictation shape: the capture VAD (`SilenceDetector` with the app's shipped defaults:
/// 1.5 s silence timeout, sensitivity 0.5, energy gate on) produces the `speechSegments` the
/// kernel hands the backend's `TranscriptionOptions`. This replay runs the same pass over whole
/// 4096-sample chunks and closes open speech at the capture end, matching `VADMonitorLoop`.
private func replayCaptureSegments(
  _ samples: [Float], detector: SilenceDetector
) async -> [SpeechSegment] {
  await detector.reset()
  var offset = 0
  while offset + SilenceDetector.chunkSize <= samples.count {
    _ = await detector.processChunk(Array(samples[offset..<(offset + SilenceDetector.chunkSize)]))
    offset += SilenceDetector.chunkSize
  }
  await detector.finalizeSegments(totalSampleCount: samples.count)
  return await detector.speechSegments
}

private struct TailReplayItem: Decodable {
  let id: String
  let path: String
  let language: String?
}

/// Reads a canonical 44-byte-header PCM16 mono WAV (the archive's `fed.wav` format) to floats.
private func readPCM16Mono(_ path: String) throws -> [Float] {
  let data = try Data(contentsOf: URL(filePath: path))
  // The #3705/#3546 evaluation corpus stores raw little-endian Float32 at 16 kHz.
  if path.hasSuffix(".f32") {
    return data.withUnsafeBytes { raw in
      (0..<(raw.count / 4)).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
    }
  }
  // Walk chunks to find "data"; the archive writes a plain RIFF header.
  var offset = 12
  while offset + 8 <= data.count {
    let id = String(decoding: data[offset..<offset + 4], as: UTF8.self)
    let size = Int(
      data[offset + 4..<offset + 8].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
    if id == "data" {
      let body = data[(offset + 8)..<min(data.count, offset + 8 + size)]
      return body.withUnsafeBytes { raw in
        raw.bindMemory(to: Int16.self).map { Float($0) / 32768 }
      }
    }
    offset += 8 + size + (size & 1)
  }
  throw CocoaError(.fileReadCorruptFile)
}

/// sha256 of the samples' little-endian Float32 bytes.
private func replaySHA(_ samples: [Float]) -> String {
  samples.withUnsafeBufferPointer { buffer in
    SHA256.hash(data: UnsafeRawBufferPointer(buffer)).map { String(format: "%02x", $0) }.joined()
  }
}

/// Deterministic low-level white noise (fixed seed, fixed RMS) for the noise-pad arm.
private func fixedNoise(count: Int, rms: Float) -> [Float] {
  var state: UInt64 = 0x3801
  let amplitude = rms * Float(3).squareRoot()  // uniform [-a, a] has RMS a/sqrt(3)
  return (0..<count).map { _ in
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    let unit = Float(state >> 40) / Float(1 << 24)
    return (unit * 2 - 1) * amplitude
  }
}

private func shape(_ samples: [Float], arm: String) -> [Float] {
  let pad = 8_000  // production `silencePaddingSamples` (500 ms at 16 kHz)
  switch arm {
  case "zeros500": return samples + [Float](repeating: 0, count: pad)
  case "nopad": return samples
  case "noise500": return samples + fixedNoise(count: pad, rms: 0.0015)
  // Production batch input for a file-like clip: the whole clip plus the unchanged padding.
  case "filtered": return samples + [Float](repeating: 0, count: pad)
  default: preconditionFailure("unknown harness arm \(arm)")
  }
}

@Suite(
  "Whisper trailing-hallucination replay harness (#3801)", .serialized, .tags(.harnessContract))
struct WhisperTailReplayHarnessTests {
  @Test(
    "replays the manifest through every arm and records raw text",
    .enabled(
      if: TailReplayConfig.isConfigured && TailReplayConfig.refilterPath == nil
        && TailReplayConfig.rescorePath == nil && !TailReplayConfig.spansOnly),
    .tags(.realBoundary), .realBoundaryRun
  )
  func replay() async throws {
    let manifest = try JSONDecoder().decode(
      [TailReplayItem].self, from: Data(contentsOf: URL(filePath: TailReplayConfig.manifestPath!)))
    let arms = TailReplayConfig.arms
    let usesMeeting = arms.contains("meeting")
    let dictationArms = ["dictation", "dictation_before"].filter { arms.contains($0) }
    let rollingArms = ["rolling", "rolling_before"].filter { arms.contains($0) }
    let usesDictation = !dictationArms.isEmpty
    let session: TranscribeCppSession? =
      arms.contains(where: { !["dictation", "dictation_before", "rolling", "rolling_before"].contains($0) })
      ? try TranscribeCppSession(modelPath: TailReplayConfig.modelPath) : nil
    defer { session?.close() }
    FileManager.default.createFile(atPath: TailReplayConfig.outPath, contents: nil)
    let out = try FileHandle(forWritingTo: URL(filePath: TailReplayConfig.outPath))
    defer { try? out.close() }

    // #4254: the production meeting arm, its identity and its silence control.
    let driver = CountingReplayDriver()
    let detectorCalls = OSAllocatedUnfairLock(initialState: 0)
    var engine: MeetingWhisperEngine<CountingReplayDriver>?
    if usesMeeting {
      let data = try Data(contentsOf: URL(filePath: TailReplayConfig.modelPath), options: .mappedIfSafe)
      let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
      try #require(digest == TailReplayConfig.turboDigest, "requires the approved turbo Q8_0 model")
      let bundle = try pinnedVADBundle()
      let made = MeetingWhisperEngine(driver: driver) { samples in
        detectorCalls.withLock { $0 += 1 }
        return try await MeetingSpeechDetector.spans(in: samples, modelBundle: bundle)
      }
      try await made.load(modelPath: TailReplayConfig.modelPath)
      engine = made
      let nativeBefore = driver.entries.withLock { $0 }
      // The model is loaded from here on: a failing control frees it before throwing.
      let control: ASRResult
      do {
        control = try await made.transcribe(samples: [Float](repeating: 0, count: 30 * 16_000), language: nil)
      } catch {
        await made.unload()
        throw error
      }
      let controlNative = driver.entries.withLock { $0 } - nativeBefore
      #expect(control.meetingSpeechPreparation == .confirmedSilence, "control: confirmed silence")
      #expect(controlNative == 0, "control: no native entry on silence")
      #expect(detectorCalls.withLock { $0 } == 1, "control: the detector really ran")
      out.write(
        try JSONSerialization.data(withJSONObject: [
          "id": "control-zeros-30s", "arm": "control", "rep": 0, "text": control.text,
          "preparation": control.meetingSpeechPreparation?.rawValue ?? "nil", "nativeCalls": controlNative,
        ]) + Data("\n".utf8))
    }
    var texts: [String: [String: String]] = [:]  // "id|rep" -> arm -> text
    var rows = 0
    // Production batch dictation backends, one per dictation arm, built once per run.
    var dictationBackends: [String: TranscribeCppWhisperBackend<CountingReplayDriver>] = [:]
    var dictationDrivers: [String: CountingReplayDriver] = [:]
    var dictationSpanID: [String: OSAllocatedUnfairLock<String?>] = [:]
    // Rolling dictation backends, one per rolling arm: the real production rolling session
    // (`TranscribeCppRollingSession`) vended by `makeStreamingSession` for a locked language.
    var rollingBackends: [String: TranscribeCppWhisperBackend<CountingReplayDriver>] = [:]
    var rollingDrivers: [String: CountingReplayDriver] = [:]
    // Live capture VAD: the dictation SilenceDetector with the app's shipped defaults, one per
    // detector arm, run over each clip before the decode. Its segments are the speechSegments
    // live dictation passes in TranscriptionOptions and the adapter's batch fallback shape.
    var captureVADs: [String: SilenceDetector] = [:]
    let detectorArms = dictationArms + rollingArms
    // The loaded model is freed on every exit: a failed clip, an error or a cancellation.
    try await ReplayCleanup.run({
    if !detectorArms.isEmpty {
      let bundle = try pinnedVADBundle()
      // Shipped dictation VAD defaults (`SettingsDefaultValues`: 1.5 s silence timeout,
      // sensitivity 0.5, energy gate on). The ASR test target does not link Services.
      let captureVADConfig = SmoothedVADConfig.fromSensitivity(0.5, energyGate: true)
      for arm in detectorArms {
        let replayDriver = CountingReplayDriver()
        let backend = TranscribeCppWhisperBackend(
          driver: replayDriver, modelVariant: "whisper-turbo",
          admittedModelPath: { TailReplayConfig.modelPath }, modelIdentity: nil,
          scopeDelivery: nil, authorizeUnload: nil, warmupDeadlineSeconds: 60)
        if arm == "dictation" {
          let spansOut = TailReplayConfig.spansOutPath
          let currentID = OSAllocatedUnfairLock<String?>(initialState: nil)
          if spansOut != nil {
            FileManager.default.createFile(atPath: spansOut!, contents: nil)
          }
          if spansOut != nil {
            dictationSpanID[arm] = currentID
          }
          await backend.setMeetingSpeechSpans { samples in
            let spans = try await MeetingSpeechDetector.spans(in: samples, modelBundle: bundle)
            if let spansOut, let id = currentID.withLock({ $0 }) {
              let line = try JSONSerialization.data(withJSONObject: [
                "id": id, "durationSamples": samples.count,
                "spans": spans.map { [$0.lowerBound, $0.upperBound] },
              ])
              if let handle = FileHandle(forWritingAtPath: spansOut) {
                handle.seekToEndOfFile()
                handle.write(line + Data("\n".utf8))
                try? handle.close()
              }
            }
            return spans
          }
        } else if arm == "rolling" {
          // The app's pinned Silero detector, on the full capture, at finalize.
          await backend.setMeetingSpeechSpans { samples in
            try await MeetingSpeechDetector.spans(in: samples, modelBundle: bundle)
          }
        } else {
          // dictation_before and rolling_before: fail open (no spans), today's release unchanged.
          await backend.setMeetingSpeechSpans { _ in throw ReplayDetectorError() }
        }
        try await backend.prepare()
        try #require(await backend.isReady)
        if dictationArms.contains(arm) {
          dictationBackends[arm] = backend
          dictationDrivers[arm] = replayDriver
        } else {
          rollingBackends[arm] = backend
          rollingDrivers[arm] = replayDriver
        }
        let captureVAD = SilenceDetector(
          silenceTimeout: 1.5, vadConfig: captureVADConfig, modelBundle: bundle)
        try await captureVAD.prepare()
        captureVADs[arm] = captureVAD
      }
    }
    for rep in 0..<TailReplayConfig.reps {
      for item in manifest {
        let samples = try readPCM16Mono(item.path)
        // Interleave arm order by repetition so no arm always runs first.
        let ordered = rep % 2 == 0 ? arms : arms.reversed()
        for arm in ordered {
          if arm == "meeting", let engine {
            let nativeBefore = driver.entries.withLock { $0 }
            let detectorBefore = detectorCalls.withLock { $0 }
            let start = ContinuousClock.now
            // Original, unpadded samples: production adds its own padding.
            let result = try await engine.transcribe(samples: samples, language: item.language)
            let ms = Double((ContinuousClock.now - start) / .microseconds(1)) / 1000
            let preparation = result.meetingSpeechPreparation
            let traced = try driver.traces.withLock { all -> [Data] in
              defer { all = [] }
              return all
            }.map { try JSONSerialization.jsonObject(with: $0) }
            #expect(
              preparation == .protectedSpeech || preparation == .confirmedSilence,
              "\(item.id): detection must run (got \(preparation?.rawValue ?? "nil"))")
            let row: [String: Any] = [
              "id": item.id, "arm": arm, "rep": rep, "ms": ms, "inputSamples": samples.count,
              "text": result.text, "preparation": preparation?.rawValue ?? "nil",
              "nativeCalls": driver.entries.withLock { $0 } - nativeBefore,
              "detectorCalls": detectorCalls.withLock { $0 } - detectorBefore,
              "segments": (result.segmentTimings ?? []).map {
                ["t0": $0.startMs as Any, "t1": $0.endMs as Any, "range": [$0.range.lowerBound, $0.range.upperBound]]
              },
              "nativeTrace": traced,
            ]
            texts["\(item.id)|\(rep)", default: [:]][arm] = result.text
            out.write(try JSONSerialization.data(withJSONObject: row) + Data("\n".utf8))
            rows += 1
            continue
          }
          if (arm == "dictation" || arm == "dictation_before"), let backend = dictationBackends[arm],
            let replayDriver = dictationDrivers[arm], let captureVAD = captureVADs[arm]
          {
            let nativeBefore = replayDriver.entries.withLock { $0 }
            let start = ContinuousClock.now
            // Live-app dictation shape: the capture VAD's speechSegments set the decode
            // envelope, exactly as the kernel hands them to transcriptionOptions, and the
            // backend's own detector call supplies the trim and VAD spans.
            let speechSegments = await replayCaptureSegments(samples, detector: captureVAD)
            let options = TranscriptionOptions(
              language: item.language, enableTimestamps: true, speechSegments: speechSegments)
            dictationSpanID[arm]?.withLock { $0 = item.id }
            let result = try await backend.transcribe(
              audioSamples: samples, options: options, onInferenceEntered: nil)
            let ms = Double((ContinuousClock.now - start) / .microseconds(1)) / 1000
            let row: [String: Any] = [
              "id": item.id, "arm": arm, "rep": rep, "ms": ms, "inputSamples": samples.count,
              "text": result.text,
              "silentTailDropped": result.silentTailDropped.map { $0 as Any } ?? NSNull(),
              "detectedLanguage": result.language.map { $0 as Any } ?? NSNull(),
              "segments": (result.segmentTimings ?? []).map {
                [
                  "range": [$0.range.lowerBound, $0.range.upperBound],
                  "startMs": $0.startMs.map { $0 as Any } ?? NSNull(),
                  "endMs": $0.endMs.map { $0 as Any } ?? NSNull(),
                ]
              },
              "nativeCalls": replayDriver.entries.withLock { $0 } - nativeBefore,
            ]
            texts["\(item.id)|\(rep)", default: [:]][arm] = result.text
            out.write(try JSONSerialization.data(withJSONObject: row) + Data("\n".utf8))
            rows += 1
            continue
          }
          if (arm == "rolling" || arm == "rolling_before"), let backend = rollingBackends[arm],
            let replayDriver = rollingDrivers[arm], let captureVAD = captureVADs[arm]
          {
            let nativeBefore = replayDriver.entries.withLock { $0 }
            let start = ContinuousClock.now
            // Live-app rolling shape: locked language "en", the backend's own
            // makeStreamingSession (a TranscribeCppRollingSession), a provider that reveals
            // the clip in 1 s blocks per pull, then stop and finalize.
            let language = item.language ?? "en"
            let options = TranscriptionOptions(
              language: language, enableTimestamps: true, speechSegments: [])
            let occupancy = await MainActor.run { VendorDecodeOccupancy() }
            guard
              let vendored = await backend.makeStreamingSession(
                options: options, vendorDecodeOccupancy: occupancy, onDecode: nil,
                cadence: .milliseconds(TailReplayConfig.rollingCadenceMs)),
              let rolling = vendored as? TranscribeCppRollingSession
            else {
              Issue.record("\(item.id): makeStreamingSession vended no rolling session")
              continue
            }
            let audio = RollingAudio(
              samples, fixedChunk: TailReplayConfig.rollingFixedChunk,
              realtime: TailReplayConfig.rollingRealtime
            ) {
              replayDriver.lastDecodeSeconds.withLock { $0 }
            }
            await rolling.start(audioSamplesProvider: audio.provider)
            while !audio.isComplete { try? await Task.sleep(for: .milliseconds(2)) }
            let reveals = audio.fullReveals
            if reveals > 0 { await rolling.cyclesCompleted(reach: reveals) }
            await rolling.noteStopRequested()
            let result = await rolling.finalize(finalSamples: [], speechSegments: [])
            let ms = Double((ContinuousClock.now - start) / .microseconds(1)) / 1000
            var row: [String: Any] = [
              "id": item.id, "arm": arm, "rep": rep, "ms": ms, "inputSamples": samples.count,
              "text": result.text ?? "",
              "accepted": result.accepted, "strategy": result.strategy,
              "silentTailDropped": result.silentTailDropped.map { $0 as Any } ?? NSNull(),
              "decodeCount": result.decodeCount, "samplesCovered": result.samplesCovered,
              "tailDecodeMs": result.tailDecodeMs, "totalDecodeTimeMs": result.totalDecodeTimeMs,
              "stopWhileDecodeInFlight": result.stopWhileDecodeInFlight,
              "nativeCalls": replayDriver.entries.withLock { $0 } - nativeBefore,
            ]
            if TailReplayConfig.env["EW_TAIL_TRACE"] != nil {
              let traced = try replayDriver.traces.withLock { all -> [Data] in
                defer { all = [] }
                return all
              }.map { try JSONSerialization.jsonObject(with: $0) }
              row["nativeTrace"] = traced
            }
            if !result.accepted {
              // The production adapter's clean batch fallback over the capture with the capture
              // VAD's speechSegments (the fixed batch path), recorded beside the rolling result.
              let speechSegments = await replayCaptureSegments(samples, detector: captureVAD)
              let fallbackOptions = TranscriptionOptions(
                language: language, enableTimestamps: true, speechSegments: speechSegments)
              let fallback = try await backend.transcribe(
                audioSamples: samples, options: fallbackOptions, onInferenceEntered: nil)
              row["fallbackText"] = fallback.text
              row["fallbackSilentTailDropped"] =
                fallback.silentTailDropped.map { $0 as Any } ?? NSNull()
              row["fallbackNativeCalls"] = replayDriver.entries.withLock { $0 } - nativeBefore
            }
            out.write(try JSONSerialization.data(withJSONObject: row) + Data("\n".utf8))
            rows += 1
            continue
          }
          let input = shape(samples, arm: arm)
          let start = ContinuousClock.now
          let result = try session!.run(samples: input, language: item.language)
          let ms = Double((ContinuousClock.now - start) / .microseconds(1)) / 1000
          var row: [String: Any] = [
            "id": item.id, "arm": arm, "rep": rep, "ms": ms,
            "inputSamples": input.count, "text": result.text, "inputSha256": replaySHA(input),
            "language": item.language as Any,
            "segments": result.segments.map {
              ["t0": $0.startMs, "t1": $0.endMs, "text": $0.text]
            },
          ]
          if arm == "filtered" {
            // #3801 C3: the REAL filter on this same native result, in the production shape for
            // a file-like clip (no VAD ranges): unpadded clip statistics, offset 0, real end =
            // clip length. Only the filter call is timed.
            let filterStart = ContinuousClock.now
            let tail = WhisperSilentTailFilter.filter(
              result, statsSamples: samples, segmentOffsetSamples: 0, realEndSample: samples.count)
            let filterMs = Double((ContinuousClock.now - filterStart) / .nanoseconds(1)) / 1_000_000
            row["filterMs"] = filterMs
            row["dropped"] = tail.dropped
            row["offsetSamples"] = 0
            row["realEndSample"] = samples.count
            row["sampleCount"] = samples.count
            row["filteredText"] = tail.result.text
            row["filteredSegments"] = tail.result.segments.map {
              ["t0": $0.startMs, "t1": $0.endMs, "text": $0.text]
            }
          }
          texts["\(item.id)|\(rep)", default: [:]][arm] = result.text
          out.write(try JSONSerialization.data(withJSONObject: row) + Data("\n".utf8))
          rows += 1
        }
      }
    }
    }, finally: {
      await engine?.unload()
      for backend in dictationBackends.values { await backend.unload() }
      for backend in rollingBackends.values { await backend.unload() }
    })
    #expect(!manifest.isEmpty)
    // Fails loudly on any silently skipped decode.
    #expect(rows == manifest.count * arms.count * TailReplayConfig.reps)
    if usesMeeting, arms.contains("zeros500") {
      try writeDiffs(manifest: manifest, texts: texts)
    }
  }

  @Test(
    "rescores a saved replay with the current comparator, without decoding",
    .enabled(if: TailReplayConfig.isRescoreConfigured)
  )
  func rescore() throws {
    let manifest = try JSONDecoder().decode(
      [TailReplayItem].self, from: Data(contentsOf: URL(filePath: TailReplayConfig.manifestPath!)))
    var texts: [String: [String: String]] = [:]
    var rows = 0
    for line in try String(contentsOfFile: TailReplayConfig.rescorePath!, encoding: .utf8).split(separator: "\n") {
      let row = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
      let arm = try #require(row["arm"] as? String)
      guard arm == "zeros500" || arm == "meeting" else { continue }
      let id = try #require(row["id"] as? String)
      let rep = try #require(row["rep"] as? Int)
      texts["\(id)|\(rep)", default: [:]][arm] = try #require(row["text"] as? String)
      rows += 1
    }
    #expect(rows == manifest.count * 2 * TailReplayConfig.reps, "every saved arm row rescored")
    try writeDiffs(manifest: manifest, texts: texts)
  }

  /// #4254: per clip and repetition, the meeting arm's ordered edits against the unfiltered
  /// `zeros500` arm, and each arm's against the reference (or NOT ADJUDICATED without one).
  private func writeDiffs(manifest: [TailReplayItem], texts: [String: [String: String]]) throws {
    var references: [String: String] = [:]
    if let path = TailReplayConfig.referencesPath {
      for line in try String(contentsOfFile: path, encoding: .utf8).split(separator: "\n") {
        let row = try #require(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        if let id = row["id"] as? String, let reference = row["reference"] as? String {
          references[id] = reference
        }
      }
    }
    func encode(_ edits: [ReplayWordDiff.Edit]) -> [[String: Any]] {
      edits.map { ["kind": $0.kind.rawValue, "position": $0.position, "expected": $0.expected as Any, "actual": $0.actual as Any] }
    }
    func versus(_ text: String, _ id: String) -> Any {
      switch ReplayWordDiff.compare(text, reference: references[id]) {
      case .compared(let edits): return encode(edits)
      case .notAdjudicated: return "NOT ADJUDICATED"
      }
    }
    var report: [[String: Any]] = []
    for item in manifest {
      for rep in 0..<TailReplayConfig.reps {
        let arms = try #require(texts["\(item.id)|\(rep)"])
        let unfiltered = try #require(arms["zeros500"])
        let meeting = try #require(arms["meeting"])
        let change = ReplayWordDiff.edits(
          expected: ReplayWordDiff.tokens(unfiltered), actual: ReplayWordDiff.tokens(meeting))
        report.append([
          "id": item.id, "rep": rep, "changed": !change.isEmpty, "meetingVsUnfiltered": encode(change),
          "meetingVsReference": versus(meeting, item.id), "unfilteredVsReference": versus(unfiltered, item.id),
        ])
      }
    }
    let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted])
    try data.write(to: URL(filePath: TailReplayConfig.diffsPath))
  }

  @Test(
    "writes the app detector's speech spans per manifest clip without decoding",
    .enabled(if: TailReplayConfig.isConfigured && TailReplayConfig.spansOnly)
  )
  func spanAudit() async throws {
    let manifest = try JSONDecoder().decode(
      [TailReplayItem].self, from: Data(contentsOf: URL(filePath: TailReplayConfig.manifestPath!)))
    let outPath = try #require(TailReplayConfig.spansOutPath, "EW_TAIL_SPANS_OUT required")
    let bundle = try pinnedVADBundle()
    FileManager.default.createFile(atPath: outPath, contents: nil)
    let out = try FileHandle(forWritingTo: URL(filePath: outPath))
    defer { try? out.close() }
    var rows = 0
    for item in manifest {
      let samples = try readPCM16Mono(item.path)
      let spans = try await MeetingSpeechDetector.spans(in: samples, modelBundle: bundle)
      let row: [String: Any] = [
        "id": item.id, "durationSamples": samples.count,
        "spans": spans.map { [$0.lowerBound, $0.upperBound] },
      ]
      out.write(try JSONSerialization.data(withJSONObject: row) + Data("\n".utf8))
      rows += 1
    }
    #expect(rows == manifest.count)
  }

  @Test(
    "re-applies the filter to saved native results and records the filtered output",
    .enabled(if: TailReplayConfig.isRefilterConfigured)
  )
  func refilter() throws {
    let manifest = try JSONDecoder().decode(
      [TailReplayItem].self, from: Data(contentsOf: URL(filePath: TailReplayConfig.manifestPath!)))
    let paths = Dictionary(uniqueKeysWithValues: manifest.map { ($0.id, $0.path) })
    let saved = try String(contentsOfFile: TailReplayConfig.refilterPath!, encoding: .utf8)
      .split(separator: "\n").map { line in
        try #require(
          try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
      }
    FileManager.default.createFile(atPath: TailReplayConfig.outPath, contents: nil)
    let out = try FileHandle(forWritingTo: URL(filePath: TailReplayConfig.outPath))
    defer { try? out.close() }
    var rows = 0
    for row in saved {
      let id = try #require(row["id"] as? String)
      let samples = try readPCM16Mono(try #require(paths[id]))
      let segments = try #require(row["segments"] as? [[String: Any]]).map { segment in
        let start = try #require(segment["t0"] as? NSNumber)
        let end = try #require(segment["t1"] as? NSNumber)
        let text = try #require(segment["text"] as? String)
        return TranscribeCppSegment(startMs: start.int64Value, endMs: end.int64Value, text: text)
      }
      let run = TranscribeCppRunResult(
        text: try #require(row["text"] as? String), detectedLanguage: nil, segments: segments)
      let filterStart = ContinuousClock.now
      let tail = WhisperSilentTailFilter.filter(
        run, statsSamples: samples, segmentOffsetSamples: 0, realEndSample: samples.count)
      let filterMs = Double((ContinuousClock.now - filterStart) / .nanoseconds(1)) / 1_000_000
      var result = row
      result["arm"] = "refiltered"
      result["filterMs"] = filterMs
      result["dropped"] = tail.dropped
      result["filteredText"] = tail.result.text
      result["filteredSegments"] = tail.result.segments.map {
        ["t0": $0.startMs, "t1": $0.endMs, "text": $0.text]
      }
      out.write(try JSONSerialization.data(withJSONObject: result) + Data("\n".utf8))
      rows += 1
    }
    #expect(rows == manifest.count)
    #expect(rows == saved.count)
  }
}
