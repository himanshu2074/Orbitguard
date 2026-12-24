import React from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight } from "lucide-react";

export const Home: React.FC = () => {
  const navigate = useNavigate();

  return (
    <div className="relative min-h-screen w-full overflow-hidden bg-[#04070d] flex items-center">
      {/* Local generated spacecraft + Earth background at ~20% opacity */}
      <div
        aria-hidden="true"
        className="absolute inset-0 bg-cover bg-center bg-no-repeat opacity-90 scale-[1.02] transition-transform duration-[2000ms]"
        style={{ backgroundImage: "url('/assets/spacecraft/orbitalguard-hero.jpg')" }}
      />

      {/* Dark aerospace gradient vignettes for legibility */}
      <div
        aria-hidden="true"
        className="absolute inset-0 bg-gradient-to-r from-[#04070d] via-[#04070d]/80 to-[#04070d]/35"
      />
      <div
        aria-hidden="true"
        className="absolute inset-0 bg-gradient-to-t from-[#04070d] via-transparent to-[#04070d]/70"
      />

      {/* First screen: strictly project name, punchline, short description, Enter Mission Control */}
      <section className="relative z-10 max-w-4xl mx-auto md:mx-0 md:ml-[10%] px-6 py-16 animate-fade-in">
        <p className="text-xs font-mono uppercase tracking-[0.35em] text-cyan-400 mb-4">
          Predict. Protect. Preserve Orbit.
        </p>

        <h1 className="font-display text-5xl sm:text-6xl lg:text-7xl font-bold tracking-[0.06em] text-white uppercase leading-none">
          ORBITALGUARD <span className="text-cyan-400">AI</span>
        </h1>

        <p className="mt-6 max-w-2xl text-base sm:text-lg text-slate-300 leading-relaxed font-normal">
          An AI-powered orbital safety platform that predicts spacecraft conjunction risk,
          simulates orbital encounters, and identifies fuel-efficient collision avoidance
          trajectories through intelligent optimization.
        </p>

        <div className="mt-10">
          <button
            type="button"
            onClick={() => navigate("/overview")}
            className="group inline-flex items-center gap-3 px-7 py-3.5 text-sm font-semibold uppercase tracking-[0.16em] text-[#04070d] bg-cyan-400 hover:bg-cyan-300 rounded-sm shadow-[0_0_24px_rgba(34,211,238,0.28)] transition"
          >
            <span>Enter Mission Control</span>
            <ArrowRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
          </button>
        </div>
      </section>
    </div>
  );
};
