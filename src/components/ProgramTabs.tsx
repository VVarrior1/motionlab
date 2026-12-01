"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const TABS = [
  { href: "/", label: "Swing" },
  { href: "/range", label: "Range" },
  { href: "/benchmark", label: "Benchmark" },
] as const;

export function ProgramTabs() {
  const pathname = usePathname();
  return (
    <nav aria-label="Programs" className="flex h-full items-stretch gap-1">
      {TABS.map((tab) => {
        const active = tab.href === "/" ? pathname === "/" : pathname.startsWith(tab.href);
        return (
          <Link
            key={tab.href}
            href={tab.href}
            aria-current={active ? "page" : undefined}
            className={`flex items-center border-b-2 px-2 text-[14px] sm:px-3 ${
              active ? "border-ink text-ink" : "border-transparent text-muted hover:text-ink"
            }`}
          >
            {tab.label}
          </Link>
        );
      })}
    </nav>
  );
}
