import "../styles/globals.css";

import { Suspense } from "react";
import type { Metadata } from "next";

import Footer from "../components/Footer";
import Nav from "../components/Nav";
import { HOME_TITLE, TITLE_TEMPLATE } from "../lib/page_titles";

export const metadata: Metadata = {
  // Every page states only what it is about; " | Fred" is appended here.
  title: { default: HOME_TITLE, template: TITLE_TEMPLATE },
  description: "An AI-driven end-to-end humanitarian impact forecasting system"
};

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
        {process.env.NODE_ENV === "development" ? (
          <script
            dangerouslySetInnerHTML={{
              __html: `(() => {
  if (typeof document === "undefined") return;
  const body = document.body;
  if (body && body.classList.contains("bg-slate-950")) {
    console.warn("Fred theme warning: body still has bg-slate-950.");
  }
})();`,
            }}
          />
        ) : null}
      </body>
    </html>
  );
};

export default RootLayout;
