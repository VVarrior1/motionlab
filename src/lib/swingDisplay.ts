/** Names and phase logic for showing a swing; no measurement happens here. */
import { SWING_EVENTS, type SwingEventName, type SwingEvents } from "../engine/types";

export const EVENT_LABELS: Record<SwingEventName, string> = {
  address: "Address",
  "toe-up": "Toe-up",
  "mid-backswing": "Mid-backswing",
  top: "Top",
  "mid-downswing": "Mid-downswing",
  impact: "Impact",
  "mid-follow-through": "Mid-follow-through",
  finish: "Finish",
};

export const EVENT_NAMES = SWING_EVENTS.map((e) => EVENT_LABELS[e]);

export interface PhaseSpan {
  id: "backswing" | "downswing" | "follow-through";
  label: string;
  from: number;
  to: number;
}

/** The three phases the timeline shades, as frame spans (inclusive start, exclusive end). */
export function phaseSpans(events: SwingEvents): PhaseSpan[] {
  const [address, , , top, , impact, , finish] = events.frames;
  return [
    { id: "backswing", label: "Backswing", from: address, to: top },
    { id: "downswing", label: "Downswing", from: top, to: impact },
    { id: "follow-through", label: "Follow-through", from: impact, to: finish },
  ];
}

/** What part of the swing frame `i` is in, for the readout under the stage. */
export function phaseAt(i: number, events: SwingEvents): string {
  const [address, , , top, , impact, , finish] = events.frames;
  const exact = events.frames.indexOf(i);
  if (exact >= 0) return EVENT_LABELS[SWING_EVENTS[exact]];
  if (i < address) return "Before address";
  if (i < top) return "Backswing";
  if (i < impact) return "Downswing";
  if (i < finish) return "Follow-through";
  return "After finish";
}
