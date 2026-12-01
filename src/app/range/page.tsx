import type { Metadata } from "next";
import { RangeWorkspace } from "@/components/range/RangeWorkspace";

export const metadata: Metadata = { title: "Range of motion · Motionlab" };

export default function RangePage() {
  return (
    <main>
      <RangeWorkspace />
    </main>
  );
}
