import Foundation
import Testing

@testable import EnviousWisprCore
@testable import EnviousWisprServices

/// Auto-paste waits a bounded time for user modifiers to clear before the Cmd+V tier refuses.
/// Without the wait, a modifier still reading as held right after the stop shortcut (a slow
/// release, or an assistive helper's synthetic chord) ends every short take clipboard-only.
@MainActor
@Suite("Paste: bounded wait for user modifiers to clear before Cmd+V")
struct PasteModifierReleaseWaitTests {

  @Test("A modifier that clears within the cap lets the paste go ahead")
  func clearsWithinCap() async {
    var reads = 0
    let result = await PasteService.awaitUserModifierRelease {
      reads += 1
      return reads < 3
    }
    guard case .met = result else {
      Issue.record("expected .met, got \(result)")
      return
    }
    #expect(reads == 3)
  }

  @Test("No modifier held: no wait at all")
  func nothingHeld() async {
    var reads = 0
    let result = await PasteService.awaitUserModifierRelease {
      reads += 1
      return false
    }
    #expect(result.metElapsed != nil)
    #expect(reads == 1)
  }

  @Test("A modifier still held at the cap expires, so the poster refuses as before")
  func heldPastCap() async {
    let start = ContinuousClock.now
    let result = await PasteService.awaitUserModifierRelease { true }
    #expect(result == .expired)
    #expect(ContinuousClock.now - start >= PasteService.modifierReleaseCap)
  }

  @Test("The diary keeps the Cmd+V tier's failure reason from dictation.completed")
  func diaryKeepsCGEventFailure() {
    let kept = DiagnosticsDiary.event(
      source: .completed,
      properties: [
        "take_id": "8D0C538C-BC8E-4C54-AB1B-A5389E00E07D",
        "paste_result": "clipboard_only",
        "paste_cgevent_failure": "pre_post_aborted",
      ])
    #expect(kept?.fields["paste_cgevent_failure"] == .string("pre_post_aborted"))
  }
}

extension DeadlinePoll.Result {
  fileprivate var metElapsed: Duration? {
    if case .met(let elapsed) = self { return elapsed }
    return nil
  }
}
