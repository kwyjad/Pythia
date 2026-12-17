import "../styles/globals.css";

import { Suspense } from "react";
import type { Metadata } from "next";

import Footer from "../components/Footer";
import Nav from "../components/Nav";
import { requestUserAgent } from "../lib/preview_ua";
import { rootMetadata } from "../lib/site_meta";

// Every page states only what it is about; " | Fred" is appended by the
// title template. metadataBase comes from NEXT_PUBLIC_SITE_URL so the link
// preview's image URL is absolute. The preview image follows the fetcher's
// User-Agent: WhatsApp gets a square, everyone else the landscape card.
export async function generateMetadata(): Promise<Metadata> {
  return rootMetadata(await requestUserAgent());
}

type RootLayoutProps = {
  children: React.ReactNode;
};

const RootLayout = ({ children }: RootLayoutProps) => {
  return (
    <html lang="en">
      <body className="flex min-h-screen flex-col">
        <Suspense>
          <Nav />
        </Suspense>
        <main className="flex-1">{children}</main>
        <Footer />
      </body>
    </html>
  );
};

export default RootLayout;
