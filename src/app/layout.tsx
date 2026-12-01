import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import { Archivo } from "next/font/google";
import { AppHeader } from "@/components/AppHeader";
import "./globals.css";

// Variable font with a width axis: the hero numbers use a wider cut than the body text.
const archivo = Archivo({
  variable: "--font-archivo",
  subsets: ["latin"],
  axes: ["wdth"],
});

export const metadata: Metadata = {
  title: "Motionlab",
  description:
    "Camera-only motion analysis in the browser: golf swing sequencing and tempo, and joint range of motion with rep tracking.",
};

export const viewport: Viewport = {
  themeColor: "#16181b",
  colorScheme: "dark",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${archivo.variable} antialiased`}>
      <body className="min-h-dvh">
        <AppHeader />
        {children}
        <footer className="mx-auto max-w-[1440px] px-4 pt-10 pb-8 text-[13px] text-faint sm:px-6">
          <p className="md:hidden">Runs on your device. Video is never uploaded.</p>
          <p>
            Pose: MediaPipe Pose Landmarker. Sample clips are CC BY;{" "}
            <a className="underline underline-offset-2 hover:text-muted" href="/samples/CREDITS.md">
              credits
            </a>
            .
          </p>
        </footer>
      </body>
    </html>
  );
}
