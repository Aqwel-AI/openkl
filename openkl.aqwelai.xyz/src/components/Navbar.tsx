import React, { useState, useEffect } from 'react';
import { FileText, Menu, X, ArrowUpRight } from 'lucide-react';
import { GithubIcon } from './GithubIcon';

interface NavbarProps {
  onOpenPaper: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({ onOpenPaper }) => {
  const [scrolled, setScrolled] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      setScrolled(window.scrollY > 20);
    };
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  return (
    <header
      className={`fixed top-0 left-0 right-0 z-40 transition-all duration-300 ${
        scrolled
          ? 'bg-[#050505]/85 backdrop-blur-md border-b border-[#1E1E1E] py-3'
          : 'bg-transparent border-b border-transparent py-5'
      }`}
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between">
          {/* Left Brand */}
          <div className="flex items-baseline space-x-3 sm:space-x-4">
            <a href="#" className="flex items-center space-x-2 group">
              <div className="w-5 h-5 rounded bg-[#111111] border border-[#2D2D2D] flex items-center justify-center group-hover:border-[#34D399] transition">
                <span className="w-2 h-2 rounded-xs bg-[#34D399] inline-block"></span>
              </div>
              <span className="font-mono text-base sm:text-lg font-bold tracking-tight text-[#F5F5F5] group-hover:text-white transition">
                OPENKL
              </span>
            </a>
            <span className="text-[10px] sm:text-xs font-mono text-[#8A8A8A] tracking-wider uppercase hidden xs:inline">
              DATA • COMPUTE • ENGINEERING
            </span>
          </div>

          {/* Desktop Right Navigation */}
          <div className="hidden md:flex items-center space-x-6">
            <button
              onClick={onOpenPaper}
              className="flex items-center space-x-1.5 text-xs font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition cursor-pointer"
            >
              <FileText className="w-3.5 h-3.5 text-[#34D399]" />
              <span>Whitepaper</span>
              <span className="text-[9px] px-1 py-0.2 bg-[#1C1C1C] border border-[#2A2A2A] rounded text-[#34D399]">
                PDF
              </span>
            </button>

            <a
              href="#architecture"
              className="text-xs font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition"
            >
              Architecture
            </a>

            <a
              href="#capabilities"
              className="text-xs font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition"
            >
              Capabilities
            </a>

            <a
              href="#development"
              className="text-xs font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition"
            >
              Development
            </a>

            <a
              href="https://github.com/AkselAghajanyan/openkl"
              target="_blank"
              rel="noopener noreferrer"
              className="flex items-center space-x-1 text-xs font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition"
            >
              <GithubIcon className="w-3.5 h-3.5" />
              <span>GitHub</span>
              <ArrowUpRight className="w-2.5 h-2.5 opacity-60" />
            </a>

            <a
              href="https://aqwel.ai"
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs font-mono text-[#8A8A8A] hover:text-[#34D399] transition flex items-center space-x-1"
            >
              <span>Aqwel AI</span>
              <ArrowUpRight className="w-2.5 h-2.5 opacity-60" />
            </a>

            {/* Subtle Status Indicator */}
            <div className="flex items-center space-x-2 pl-2 border-l border-[#222222]">
              <span className="w-2 h-2 rounded-full bg-[#34D399] animate-pulse-slow shadow-[0_0_8px_rgba(52,211,153,0.5)]"></span>
              <span className="text-[11px] font-mono tracking-wider text-[#8A8A8A]">
                IN DEVELOPMENT
              </span>
            </div>
          </div>

          {/* Mobile Menu Button */}
          <div className="flex md:hidden items-center space-x-3">
            <div className="flex items-center space-x-1.5 px-2 py-0.5 rounded bg-[#111] border border-[#222]">
              <span className="w-1.5 h-1.5 rounded-full bg-[#34D399] animate-pulse-slow"></span>
              <span className="text-[10px] font-mono text-[#8A8A8A]">IN DEV</span>
            </div>
            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="p-1.5 text-[#8A8A8A] hover:text-[#F5F5F5]"
              aria-label="Toggle menu"
            >
              {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>

        {/* Mobile Dropdown */}
        {mobileMenuOpen && (
          <div className="md:hidden mt-3 p-4 bg-[#0A0A0A] border border-[#222222] rounded-lg flex flex-col space-y-3 font-mono text-xs text-[#8A8A8A]">
            <button
              onClick={() => {
                setMobileMenuOpen(false);
                onOpenPaper();
              }}
              className="flex items-center space-x-2 text-left py-1 text-[#F5F5F5]"
            >
              <FileText className="w-4 h-4 text-[#34D399]" />
              <span>Read Whitepaper (PDF)</span>
            </button>
            <a
              href="#architecture"
              onClick={() => setMobileMenuOpen(false)}
              className="py-1 hover:text-[#F5F5F5]"
            >
              Systems Architecture
            </a>
            <a
              href="#capabilities"
              onClick={() => setMobileMenuOpen(false)}
              className="py-1 hover:text-[#F5F5F5]"
            >
              Core Capabilities
            </a>
            <a
              href="#development"
              onClick={() => setMobileMenuOpen(false)}
              className="py-1 hover:text-[#F5F5F5]"
            >
              Development Status
            </a>
            <div className="pt-2 border-t border-[#1C1C1C] flex justify-between items-center">
              <a
                href="https://github.com/AkselAghajanyan/openkl"
                target="_blank"
                rel="noopener noreferrer"
                className="hover:text-[#F5F5F5]"
              >
                GitHub ↗
              </a>
              <a
                href="https://aqwel.ai"
                target="_blank"
                rel="noopener noreferrer"
                className="text-[#34D399]"
              >
                Aqwel AI ↗
              </a>
            </div>
          </div>
        )}
      </div>
    </header>
  );
};
