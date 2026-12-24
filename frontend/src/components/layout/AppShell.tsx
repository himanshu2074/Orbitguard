import React from "react";
import { TopNavigation } from "../navigation/TopNavigation";

export const AppShell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  return (
    <div className="min-h-screen flex flex-col bg-[#04070d] mission-grid-bg text-slate-100">
      <TopNavigation />
      <main className="flex-1 max-w-[1600px] w-full mx-auto px-4 py-5">{children}</main>
    </div>
  );
};
