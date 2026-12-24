import React from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error.message || "Unexpected rendering error" };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#04070d] text-slate-100 flex items-center justify-center p-6">
          <div className="mc-panel max-w-lg w-full p-6 rounded">
            <div className="flex items-center gap-3 text-red-400 mb-3">
              <AlertTriangle className="w-5 h-5" />
              <h2 className="font-display text-lg font-semibold">Mission Control Render Fault</h2>
            </div>
            <p className="text-sm text-slate-300 font-mono mb-4">{this.state.message}</p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: "" })}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium uppercase tracking-wider bg-cyan-500/15 text-cyan-300 border border-cyan-500/40 rounded hover:bg-cyan-500/25 transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Recover Console
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
