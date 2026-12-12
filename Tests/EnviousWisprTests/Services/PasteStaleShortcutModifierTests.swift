import AppKit
import CoreGraphics
import Foundation
import Testing

@testable import EnviousWisprCore
@testable import EnviousWisprServices

/// #5326: a Toggle record chord sent with no modifier release (a helper that posts Control+Space
/// as key events carrying the Control flag) leaves Control reading as held for seconds, so the
/// held-modifier guard refused every auto-paste. Auto-paste now treats only that chord's own
/// Control or Option as stale, and only while no modifier has changed since the press.
///
/// Product Outcome: when this fails, a take stopped by such a chord ends clipboard-only again, or
/// a modifier the user really pressed after the chord no longer blocks the synthetic Cmd+V.
@MainActor
@Suite("Paste: stale modifiers from the Toggle record chord (#5326)")
struct PasteStaleShortcutModifierTests {

  private let press = PasteService.RecordShortcutPress(modifiers: .maskControl, uptime: 100)

  @Test("Control still set with no modifier change since the press is stale")
  func staleWhenNothingChangedSincePress() {
    // Pressed 3 s ago, last flagsChanged 10 s ago (before the press): nothing released it.
    let stale = PasteService.staleShortcutModifiers(
      held: .maskControl, press: press, now: 103, secondsSinceLastFlagsChanged: 10)
    #expect(stale == .maskControl)
    #expect(!PasteService.userModifiersHeld(in: .maskControl, ignoring: stale))
  }

  @Test("Any modifier change after the press makes the state live again")
  func liveAfterNewerModifierEvent() {
    // A flagsChanged 1 s ago is newer than the press 3 s ago: the guard decides as before.
    let stale = PasteService.staleShortcutModifiers(
      held: .maskControl, press: press, now: 103, secondsSinceLastFlagsChanged: 1)
    #expect(stale.isEmpty)
    #expect(PasteService.userModifiersHeld(in: .maskControl, ignoring: stale))
  }

  @Test("Only the chord's own Control/Option are stale; other held modifiers still block")
  func otherModifiersStillBlock() {
    let stale = PasteService.staleShortcutModifiers(
      held: [.maskControl, .maskShift], press: press, now: 103, secondsSinceLastFlagsChanged: 10)
    #expect(stale == .maskControl)
    #expect(PasteService.userModifiersHeld(in: [.maskControl, .maskShift], ignoring: stale))

    // Option held while the chord is Control+Space: not the chord's, so never stale.
    let option = PasteService.staleShortcutModifiers(
      held: .maskAlternate, press: press, now: 103, secondsSinceLastFlagsChanged: 10)
    #expect(option.isEmpty)

    // A Command or Shift chord is never remembered: those always block.
    #expect(
      PasteService.recordShortcutPress(modifiers: [.maskCommand, .maskShift], uptime: 100) == nil)
    #expect(
      PasteService.recordShortcutPress(modifiers: [.maskControl, .maskShift], uptime: 100)
        == PasteService.RecordShortcutPress(modifiers: .maskControl, uptime: 100))
  }

  @Test("No press, nothing held, or a clock that went backwards: no allowance")
  func noAllowanceWithoutPress() {
    #expect(
      PasteService.staleShortcutModifiers(
        held: .maskControl, press: nil, now: 103, secondsSinceLastFlagsChanged: 10
      ).isEmpty)
    #expect(
      PasteService.staleShortcutModifiers(
        held: [], press: press, now: 103, secondsSinceLastFlagsChanged: 10
      ).isEmpty)
    #expect(
      PasteService.staleShortcutModifiers(
        held: .maskControl, press: press, now: 99, secondsSinceLastFlagsChanged: 10
      ).isEmpty)
  }

  @Test("The allowance lasts one paste window and no longer")
  func allowanceLifetime() {
    let allowance = PasteService.StaleShortcutAllowance(flags: .maskControl, uptime: 50)
    #expect(PasteService.allowanceFlags(allowance, now: 50.5) == .maskControl)
    #expect(PasteService.allowanceFlags(allowance, now: 53).isEmpty)
    #expect(PasteService.allowanceFlags(allowance, now: 49).isEmpty)
    #expect(PasteService.allowanceFlags(nil, now: 50).isEmpty)
  }

  @Test("The release is a flagsChanged Control key-up that keeps every other modifier")
  func releaseEventsKeepOtherModifiers() throws {
    let held = CGEventFlags(
      rawValue: CGEventFlags.maskControl.rawValue | CGEventFlags.maskShift.rawValue | 0x1)
    let events = PasteService.staleModifierReleaseEvents(
      releasing: .maskControl, held: held, source: CGEventSource(stateID: .privateState))
    #expect(events.count == 1)
    let release = try #require(events.first)
    #expect(release.type == .flagsChanged)
    #expect(release.getIntegerValueField(.keyboardEventKeycode) == 59)
    #expect(!release.flags.contains(.maskControl))
    #expect(release.flags.rawValue & 0x1 == 0)
    #expect(release.flags.contains(.maskShift))
    #expect(
      release.getIntegerValueField(.eventSourceUserData) == SyntheticKeyboardEventMarker.userData)
  }

  @Test("A stale press posts its release and latches the allowance; no press, no release")
  func releaseLatchesAllowance() {
    var posted: [CGEvent] = []
    var latched: [PasteService.StaleShortcutAllowance] = []
    let stale = PasteService.releaseStaleRecordShortcutModifiers(
      consumePress: { press }, latch: { latched.append($0) },
      sampleFlags: { .maskControl }, secondsSinceLastFlagsChanged: { 10 },
      now: { 103 }, post: { posted += $0 })
    #expect(stale == .maskControl)
    #expect(posted.count == 1)
    #expect(latched == [PasteService.StaleShortcutAllowance(flags: .maskControl, uptime: 103)])

    // Press already consumed (nil): nothing posted, nothing latched, guard as before.
    let again = PasteService.releaseStaleRecordShortcutModifiers(
      consumePress: { nil }, latch: { _ in Issue.record("no allowance without a press") },
      sampleFlags: { .maskControl }, secondsSinceLastFlagsChanged: { 10 },
      now: { 104 }, post: { _ in Issue.record("nothing to release") })
    #expect(again.isEmpty)

    // A real release since the press (newer flagsChanged): nothing posted either.
    let live = PasteService.releaseStaleRecordShortcutModifiers(
      consumePress: { press }, latch: { _ in Issue.record("live state, no allowance") },
      sampleFlags: { .maskControl }, secondsSinceLastFlagsChanged: { 0.5 },
      now: { 103 }, post: { _ in Issue.record("live state, nothing to release") })
    #expect(live.isEmpty)
  }

  @Test("Binding modifiers map to CGEvent flags")
  func bindingFlags() {
    #expect(PasteService.cgEventFlags(from: [.control]) == .maskControl)
    #expect(
      PasteService.cgEventFlags(from: [.command, .option, .shift])
        == [.maskCommand, .maskAlternate, .maskShift])
  }
}
