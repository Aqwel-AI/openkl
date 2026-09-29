import React from 'react';
import { FileText, ArrowDown, ExternalLink, Cpu, HardDrive, Layers, Activity } from 'lucide-react';
import { SystemsCanvas } from './SystemsCanvas';

interface HeroProps {
  onOpenPaper: () => void;
}

export const Hero: React.FC<HeroProps> = ({ onOpenPaper }) => {
  return (
    <section className="relative min-h-screen flex flex-col justify-between pt-28 pb-12 px-4 sm:px-6 lg:px-8 border-b border-[#1C1C1C] overflow-hidden bg-[#050505]">
      {/* Background 60fps Computational Infrastructure Simulation */}
      <SystemsCanvas />

      {/* Subtle radial gradient overlay for focus */}
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] from-transparent via-[#050505]/40 to-[#050505] pointer-events-none" />

      {/* Top / Main Hero Content */}
      <div className="max-w-7xl mx-auto w-full relative z-10 my-auto py-12">
        <div className="max-w-4xl">
          {/* Status & Lab Badges */}
          <div className="flex flex-wrap items-center gap-2.5 font-mono text-xs mb-8">
            <div className="inline-flex items-center space-x-2 px-3 py-1 rounded bg-[#0E0E0E] border border-[#222222] text-[#F5F5F5]">
              <span className="w-2 h-2 rounded-full bg-[#34D399] animate-pulse-slow"></span>
              <span className="text-[#8A8A8A]">OPENKL / DEVELOPMENT BUILD</span>
            </div>

            <div className="inline-flex items-center space-x-1.5 px-2.5 py-1 rounded bg-[#09150F] border border-[#1E4330] text-[#34D399]">
              <span>●</span>
              <span>CURRENTLY IN DEVELOPMENT</span>
            </div>

            <div className="inline-flex items-center space-x-1 px-2.5 py-1 rounded bg-[#0F0F0F] border border-[#1E1E1E] text-[#8A8A8A]">
              <span>AQWEL AI RESEARCH</span>
            </div>
          </div>

          {/* Huge Editorial Headline */}
          <h1 className="text-4xl sm:text-6xl md:text-7xl lg:text-8xl font-mono font-medium tracking-tighter text-[#F5F5F5] leading-[0.95] uppercase">
            THE INFRASTRUCTURE<br />
            LAYER FOR<br />
            <span className="text-[#34D399]">DATA SCIENCE.</span>
          </h1>

          {/* Editorial Supporting Copy */}
          <p className="mt-8 text-lg sm:text-xl md:text-2xl text-[#8A8A8A] font-light leading-relaxed max-w-2xl">
            OpenKL is an experimental high-performance foundation for data engineering, scientific computing, and data-intensive workloads.
          </p>

          {/* Action Row */}
          <div className="mt-10 flex flex-wrap items-center gap-4">
            <button
              onClick={onOpenPaper}
              className="inline-flex items-center space-x-2.5 px-6 py-3.5 rounded bg-[#F5F5F5] text-[#050505] font-mono text-xs font-semibold hover:bg-white transition shadow-lg cursor-pointer"
            >
              <FileText className="w-4 h-4 text-[#050505]" />
              <span>Read Technical Paper (PDF)</span>
            </button>

            <a
              href="#architecture"
              className="inline-flex items-center space-x-2 px-5 py-3.5 rounded bg-[#0E0E0E] hover:bg-[#161616] border border-[#262626] text-[#CCCCCC] hover:text-[#F5F5F5] font-mono text-xs transition"
            >
              <span>Explore Architecture</span>
              <ArrowDown className="w-3.5 h-3.5 text-[#34D399]" />
            </a>

            <a
              href="https://github.com/AkselAghajanyan/openkl"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center space-x-1.5 px-4 py-3.5 rounded bg-transparent hover:bg-[#111111] text-[#8A8A8A] hover:text-[#F5F5F5] font-mono text-xs transition"
            >
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
          </div>
        </div>
      </div>

      {/* Bottom Technical Telemetry Ticker */}
      <div className="max-w-7xl mx-auto w-full relative z-10 pt-8 border-t border-[#191919]">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 font-mono text-xs text-[#8A8A8A]">
          <div className="flex items-center space-x-2.5">
            <HardDrive className="w-4 h-4 text-[#34D399]" />
            <div>
              <span className="text-[#F5F5F5] block font-medium">CACHE-ALIGNED</span>
              <span className="text-[10px] text-[#666666]">64-Byte Arena Allocators</span>
            </div>
          </div>

          <div className="flex items-center space-x-2.5">
            <Cpu className="w-4 h-4 text-[#34D399]" />
            <div>
              <span className="text-[#F5F5F5] block font-medium">SIMD VECTORIZATION</span>
              <span className="text-[10px] text-[#666666]">AVX-512 & NEON Kernels</span>
            </div>
          </div>

          <div className="flex items-center space-x-2.5">
            <Layers className="w-4 h-4 text-[#34D399]" />
            <div>
              <span className="text-[#F5F5F5] block font-medium">ZERO-COPY INTEROP</span>
              <span className="text-[10px] text-[#666666]">Arrow & DLPack Buffers</span>
            </div>
          </div>

          <div className="flex items-center space-x-2.5">
            <Activity className="w-4 h-4 text-[#34D399]" />
            <div>
              <span className="text-[#F5F5F5] block font-medium">RESEARCH MATURITY</span>
              <span className="text-[10px] text-[#34D399]">Active Pre-Alpha Phase</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
