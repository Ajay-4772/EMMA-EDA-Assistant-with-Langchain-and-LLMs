import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EMMA — AI Data Analytics Workbench",
  description: "Free, open-source analytics workbench powered by DuckDB, streaming windows, company context, and verifiable Proof Cards.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
