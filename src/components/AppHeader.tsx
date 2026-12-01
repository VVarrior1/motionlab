import Link from "next/link";
import { ProgramTabs } from "./ProgramTabs";

export const REPO_URL = "https://github.com/VVarrior1/motionlab";

export function AppHeader() {
  return (
    <header className="border-b border-line">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center gap-4 px-4 sm:gap-8 sm:px-6">
        <Link href="/" className="text-[17px] font-semibold tracking-[-0.01em] [font-stretch:112%]">
          Motionlab
        </Link>
        <ProgramTabs />
        <p className="ml-auto hidden text-[13px] text-faint md:block">Runs on your device. Video is never uploaded.</p>
        <a
          href={REPO_URL}
          className="ml-auto text-[13px] text-muted hover:text-ink md:ml-0"
          target="_blank"
          rel="noreferrer"
        >
          GitHub
        </a>
      </div>
    </header>
  );
}
