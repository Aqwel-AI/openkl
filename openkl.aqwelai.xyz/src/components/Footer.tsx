import React from 'react';
import { ArrowUpRight, Mail } from 'lucide-react';
import { GithubIcon } from './GithubIcon';

interface FooterProps {
  onOpenPaper: () => void;
}

export const Footer: React.FC<FooterProps> = ({ onOpenPaper }) => {
  return (
    <footer className="border-t border-[#1C1C1C] bg-[#050505] text-[#8A8A8A]">
      {/* Aqwel AI Project Section */}
      <div className="py-24 px-4 sm:px-6 lg:px-8 max-w-7xl mx-auto border-b border-[#1A1A1A]">
        <div className="max-w-3xl">
          <div className="flex items-center space-x-2 font-mono text-xs text-[#34D399] mb-4">
            <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]"></span>
            <span>RESEARCH INITIATIVE</span>
          </div>

          <h3 className="font-mono text-2xl sm:text-3xl font-semibold text-[#F5F5F5] tracking-tight mb-2">
            OPENKL
          </h3>
          <p className="font-mono text-xs text-[#8A8A8A] uppercase tracking-wider mb-6">
            An Aqwel AI project.
          </p>

          <blockquote className="text-xl sm:text-2xl text-[#CCCCCC] font-light leading-relaxed border-l-2 border-[#34D399] pl-5 my-6 italic">
            “Open research and infrastructure for the next generation of intelligent systems.”
          </blockquote>

          <div className="mt-8 flex flex-wrap items-center gap-6">
            <a
              href="https://aqwel.ai"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center space-x-2 text-sm font-mono text-[#F5F5F5] hover:text-[#34D399] transition group"
            >
              <span>Aqwel AI Research</span>
              <ArrowUpRight className="w-4 h-4 group-hover:translate-x-0.5 group-hover:-translate-y-0.5 transition" />
            </a>

            <a
              href="mailto:aksel.aghajanyan@aqwel.ai"
              className="inline-flex items-center space-x-2 text-sm font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition"
            >
              <Mail className="w-4 h-4 text-[#34D399]" />
              <span>Contact Lead: Aksel Aghajanyan</span>
            </a>
          </div>
        </div>
      </div>

      {/* Main Footer Links & Copyright */}
      <div className="py-12 px-4 sm:px-6 lg:px-8 max-w-7xl mx-auto">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-8 items-start justify-between">
          {/* Col 1: Brand & Tagline */}
          <div className="md:col-span-5 space-y-2">
            <div className="flex items-center space-x-2">
              <span className="font-mono text-base font-bold text-[#F5F5F5]">OPENKL</span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#111111] border border-[#222222] text-[#8A8A8A]">
                v0.1-alpha
              </span>
            </div>
            <p className="text-xs font-mono text-[#777777] max-w-sm">
              High-performance infrastructure for data-intensive computing and scientific workloads.
            </p>
          </div>

          {/* Col 2: Navigation Links */}
          <div className="md:col-span-7 flex flex-wrap gap-8 justify-start md:justify-end font-mono text-xs">
            <div className="space-y-2">
              <span className="text-[10px] text-[#555555] tracking-wider uppercase block">
                RESEARCH
              </span>
              <ul className="space-y-1.5">
                <li>
                  <button
                    onClick={onOpenPaper}
                    className="hover:text-[#F5F5F5] transition text-left cursor-pointer"
                  >
                    Technical Whitepaper (PDF)
                  </button>
                </li>
                <li>
                  <a href="#architecture" className="hover:text-[#F5F5F5] transition">
                    Systems Architecture
                  </a>
                </li>
                <li>
                  <a href="#capabilities" className="hover:text-[#F5F5F5] transition">
                    Subsystems & Kernels
                  </a>
                </li>
              </ul>
            </div>

            <div className="space-y-2">
              <span className="text-[10px] text-[#555555] tracking-wider uppercase block">
                DEVELOPMENT
              </span>
              <ul className="space-y-1.5">
                <li>
                  <a
                    href="https://github.com/AkselAghajanyan/openkl"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hover:text-[#F5F5F5] transition flex items-center space-x-1"
                  >
                    <GithubIcon className="w-3.5 h-3.5 mr-1" />
                    <span>GitHub Repository</span>
                    <ArrowUpRight className="w-3 h-3 opacity-60 ml-0.5" />
                  </a>
                </li>
                <li>
                  <a href="#development" className="hover:text-[#F5F5F5] transition">
                    Subsystem Maturity Matrix
                  </a>
                </li>
                <li>
                  <span className="text-[#555555]">Documentation (Early)</span>
                </li>
              </ul>
            </div>

            <div className="space-y-2">
              <span className="text-[10px] text-[#555555] tracking-wider uppercase block">
                ORGANIZATION
              </span>
              <ul className="space-y-1.5">
                <li>
                  <a
                    href="https://aqwel.ai"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="hover:text-[#34D399] transition flex items-center space-x-1"
                  >
                    <span>Aqwel AI</span>
                    <ArrowUpRight className="w-3 h-3 opacity-60" />
                  </a>
                </li>
                <li>
                  <a
                    href="mailto:aksel.aghajanyan@aqwel.ai"
                    className="hover:text-[#F5F5F5] transition"
                  >
                    Inquire: Private Pilot
                  </a>
                </li>
                <li>
                  <span className="text-[#555555]">PyPI (Upcoming)</span>
                </li>
              </ul>
            </div>
          </div>
        </div>

        {/* Bottom Bar */}
        <div className="mt-12 pt-6 border-t border-[#161616] flex flex-col sm:flex-row items-center justify-between gap-4 font-mono text-[11px] text-[#555555]">
          <div>
            © 2026 Aqwel AI. Designed and developed by Aksel Aghajanyan. All rights reserved.
          </div>
          <div className="flex items-center space-x-2">
            <span className="w-1.5 h-1.5 rounded-full bg-[#34D399] animate-pulse-slow"></span>
            <span className="text-[#8A8A8A]">CURRENTLY IN DEVELOPMENT</span>
          </div>
        </div>
      </div>
    </footer>
  );
};
