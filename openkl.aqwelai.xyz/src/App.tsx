import { useState } from 'react';
import { FileText, ArrowUpRight, Mail } from 'lucide-react';
import { OpenKLCircuit } from './components/OpenKLCircuit';
import { PaperModal } from './components/PaperModal';
import { GithubIcon } from './components/GithubIcon';

export function App() {
  const [isPaperModalOpen, setIsPaperModalOpen] = useState(false);

  return (
    <main className="h-screen w-screen overflow-hidden bg-[#000000] text-[#F5F5F5] font-sans flex flex-col justify-between select-none relative">
      {/* Background subtle technical grid */}
      <div className="absolute inset-0 tech-grid-pattern opacity-25 pointer-events-none" />

      {/* TOP HEADER */}
      <header className="relative z-20 w-full px-6 sm:px-10 py-5 flex items-center justify-between border-b border-[#141414]">
        {/* Brand */}
        <div className="flex items-baseline space-x-3">
          <div className="flex items-center space-x-2">
            <div className="w-5 h-5 rounded bg-[#111111] border border-[#2D2D2D] flex items-center justify-center">
              <span className="w-2 h-2 rounded-xs bg-[#00D26A] inline-block shadow-[0_0_8px_rgba(0,210,106,0.6)]"></span>
            </div>
            <span className="font-mono text-base sm:text-lg font-bold tracking-tight text-[#F5F5F5]">
              OPENKL
            </span>
          </div>
          <span className="text-[10px] sm:text-xs font-mono text-[#666666] tracking-wider uppercase hidden sm:inline">
            DATA • COMPUTE • INFRASTRUCTURE
          </span>
        </div>

        {/* Top Right Quick Actions */}
        <div className="flex items-center space-x-5 font-mono text-xs">
          <button
            onClick={() => setIsPaperModalOpen(true)}
            className="flex items-center space-x-1.5 text-[#8A8A8A] hover:text-[#F5F5F5] transition cursor-pointer"
          >
            <FileText className="w-3.5 h-3.5 text-[#00D26A]" />
            <span>Whitepaper</span>
            <span className="text-[9px] px-1 py-0.2 bg-[#141414] border border-[#242424] rounded text-[#00D26A]">
              PDF
            </span>
          </button>

          <a
            href="https://github.com/AkselAghajanyan/openkl"
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center space-x-1 text-[#8A8A8A] hover:text-[#F5F5F5] transition"
          >
            <GithubIcon className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">GitHub</span>
            <ArrowUpRight className="w-2.5 h-2.5 opacity-60" />
          </a>

          {/* Status Indicator */}
          <div className="flex items-center space-x-2 pl-3 border-l border-[#222222]">
            <span className="w-2 h-2 rounded-full bg-[#00D26A] animate-pulse-slow shadow-[0_0_8px_rgba(0,210,106,0.7)]"></span>
            <span className="text-[11px] font-mono tracking-wider text-[#8A8A8A] hidden xs:inline">
              IN DEVELOPMENT
            </span>
          </div>
        </div>
      </header>

      {/* CENTER / HERO CONTENT (100VH FOCUS) */}
      <section className="relative z-10 flex-1 flex flex-col items-center justify-center text-center px-4 max-w-4xl mx-auto my-auto py-2 sm:py-4">
        {/* Research Pill */}
        <div className="inline-flex items-center space-x-2 px-3 py-1 rounded-full bg-[#0A0A0A] border border-[#222222] text-[11px] font-mono text-[#8A8A8A] mb-5 sm:mb-6">
          <span className="w-1.5 h-1.5 rounded-full bg-[#00D26A] animate-pulse-slow"></span>
          <span>AQWEL AI RESEARCH</span>
          <span className="text-[#444]">•</span>
          <span className="text-[#AAAAAA]">SYSTEMS INFRASTRUCTURE</span>
        </div>

        {/* Editorial Headline */}
        <h1 className="text-3xl sm:text-5xl md:text-6xl lg:text-7xl font-sans font-semibold tracking-[-0.03em] text-[#FFFFFF] leading-[1.04] uppercase">
          OPENKL IS IN PROCESS<br />
          <span className="text-[#00D26A]">OF DEVELOPMENT.</span>
        </h1>

        {/* Supporting Copy */}
        <p className="mt-4 sm:mt-5 text-sm sm:text-base md:text-lg text-[#8A8A8A] max-w-2xl font-light leading-relaxed">
          An experimental high-performance data engineering and scientific computing foundation.
          Engineered for memory-aware execution graphs, zero-copy columnar primitives, and heterogeneous hardware acceleration.
        </p>

        {/* Action Buttons */}
        <div className="mt-7 sm:mt-8 flex flex-wrap items-center justify-center gap-3 font-mono text-xs">
          <button
            onClick={() => setIsPaperModalOpen(true)}
            className="inline-flex items-center space-x-2 px-5 py-2.5 rounded bg-[#F5F5F5] text-[#050505] font-semibold hover:bg-white transition cursor-pointer shadow-md"
          >
            <FileText className="w-4 h-4 text-[#050505]" />
            <span>Read Technical Paper (PDF)</span>
          </button>

          <a
            href="https://github.com/AkselAghajanyan/openkl"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center space-x-2 px-4 py-2.5 rounded bg-[#0D0D0D] hover:bg-[#161616] border border-[#262626] text-[#CCCCCC] hover:text-[#F5F5F5] transition"
          >
            <GithubIcon className="w-3.5 h-3.5" />
            <span>GitHub Repository</span>
            <ArrowUpRight className="w-3 h-3 opacity-60" />
          </a>

          <a
            href="mailto:aksel.aghajanyan@aqwel.ai"
            className="inline-flex items-center space-x-2 px-4 py-2.5 rounded bg-[#0A0A0A] hover:bg-[#121212] border border-[#202020] text-[#8A8A8A] hover:text-[#00D26A] transition"
          >
            <Mail className="w-3.5 h-3.5 text-[#00D26A]" />
            <span>Inquire: Private Pilot</span>
          </a>
        </div>
      </section>

      {/* FOOTER & VECTOR GRAPHIC (EXACTLY LIKE THE REFERENCE SCREENSHOT) */}
      <footer className="relative z-10 w-full flex flex-col justify-end pt-2">
        {/* Sleek Minimal Meta Bar */}
        <div className="max-w-7xl mx-auto w-full px-6 sm:px-10 pb-3 flex items-center justify-between text-xs font-mono text-[#777777]">
          {/* Left: Aqwel AI Logo + Copyright */}
          <div className="flex items-center space-x-2.5">
            <svg
              className="w-4 h-4 text-[#FFFFFF]"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            >
              <rect x="3" y="3" width="18" height="18" rx="4" />
              <circle cx="12" cy="12" r="3" fill="#00D26A" />
            </svg>
            <span className="text-[#CCCCCC]">Aqwel AI © 2026</span>
          </div>

          {/* Right: Meta Links */}
          <div className="flex items-center space-x-6">
            <a
              href="mailto:aksel.aghajanyan@aqwel.ai"
              className="hover:text-[#FFFFFF] transition hidden md:inline"
            >
              Terms of research
            </a>
            <button
              onClick={() => setIsPaperModalOpen(true)}
              className="hover:text-[#00D26A] transition cursor-pointer"
            >
              Technical report
            </button>
            <a
              href="https://github.com/AkselAghajanyan/openkl"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#FFFFFF] transition"
            >
              GitHub
            </a>
          </div>
        </div>

        {/* Monumental OPENKL Circuit Vector Graphic */}
        <div className="w-full max-w-6xl mx-auto px-4 overflow-hidden">
          <OpenKLCircuit className="w-full h-24 sm:h-32 md:h-40 lg:h-48 transform translate-y-3" />
        </div>
      </footer>

      {/* Modal for PDF paper viewer */}
      <PaperModal isOpen={isPaperModalOpen} onClose={() => setIsPaperModalOpen(false)} />
    </main>
  );
}

export default App;
