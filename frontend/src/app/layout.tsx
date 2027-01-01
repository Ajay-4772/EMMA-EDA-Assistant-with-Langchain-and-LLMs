import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EMMA — Data Analytics Assistant",
  description: "Clean, fast AI data analytics workbench powered by DuckDB and verifiable Proof Cards.",
  icons: {
    icon: "/emma-logo.svg",
    shortcut: "/emma-logo.svg",
    apple: "/emma-logo.svg",
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossOrigin="anonymous" />
        <link
          href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap"
          rel="stylesheet"
        />
      </head>
      <body className="font-sans antialiased bg-white text-black selection:bg-black selection:text-white">
        {children}
      </body>
    </html>
  );
}
