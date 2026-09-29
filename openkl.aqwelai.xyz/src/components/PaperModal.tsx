import React, { useEffect } from 'react';
import { X, Download, FileText, ExternalLink, ShieldCheck, CheckCircle2 } from 'lucide-react';

interface PaperModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const PaperModal: React.FC<PaperModalProps> = ({ isOpen, onClose }) => {
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    if (isOpen) {
      document.body.style.overflow = 'hidden';
      window.addEventListener('keydown', handleKeyDown);
    } else {
      document.body.style.overflow = 'unset';
    }
    return () => {
      document.body.style.overflow = 'unset';
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-6 bg-black/85 backdrop-blur-md transition-all">
      <div 
        className="relative w-full max-w-5xl h-[92vh] bg-[#0A0A0A] border border-[#262626] rounded-lg shadow-2xl flex flex-col overflow-hidden text-[#F5F5F5]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header Bar */}
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#1E1E1E] bg-[#0E0E0E]">
          <div className="flex items-center space-x-3">
            <div className="p-1.5 bg-[#161616] border border-[#2B2B2B] rounded">
              <FileText className="w-4 h-4 text-[#34D399]" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="font-mono text-xs font-semibold text-[#F5F5F5] tracking-wide">
                  AQWEL AI TECHNICAL WHITEPAPER
                </span>
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#1C1C1C] border border-[#2B2B2B] text-[#34D399]">
                  SEPTEMBER 2026
                </span>
              </div>
              <p className="text-[11px] text-[#8A8A8A] font-mono mt-0.5">
                Author: Aksel Aghajanyan • Aqwel AI Research Group
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-2">
            <a
              href="/openkl-technical-report.pdf"
              download="OpenKL_Technical_Report_Aqwel_AI.pdf"
              className="inline-flex items-center space-x-1.5 px-3 py-1.5 bg-[#181818] hover:bg-[#222222] border border-[#333333] hover:border-[#444] rounded text-xs font-mono text-[#F5F5F5] transition"
            >
              <Download className="w-3.5 h-3.5 text-[#34D399]" />
              <span>Download PDF</span>
            </a>
            <a
              href="/openkl-technical-report.pdf"
              target="_blank"
              rel="noopener noreferrer"
              className="hidden sm:inline-flex items-center space-x-1 px-2.5 py-1.5 bg-[#141414] hover:bg-[#1E1E1E] border border-[#2A2A2A] rounded text-xs font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              <span>New Tab</span>
            </a>
            <button
              onClick={onClose}
              className="p-1.5 hover:bg-[#1C1C1C] text-[#8A8A8A] hover:text-[#F5F5F5] rounded transition"
              aria-label="Close modal"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Paper Overview Sub-bar */}
        <div className="bg-[#080808] px-5 py-2.5 border-b border-[#1A1A1A] flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-[#8A8A8A]">
          <div className="flex items-center space-x-4">
            <span className="flex items-center space-x-1 text-[#34D399]">
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>Peer-Level Architectural Study</span>
            </span>
            <span className="hidden md:inline text-[#555]">•</span>
            <span className="hidden md:inline">Memory Subsystem & Zero-Copy Primitives</span>
          </div>
          <div className="flex items-center space-x-2 text-[11px]">
            <CheckCircle2 className="w-3 h-3 text-[#34D399]" />
            <span>OpenKL v0.1 Research Synthesis</span>
          </div>
        </div>

        {/* PDF Embedded Container */}
        <div className="flex-1 w-full bg-[#111111] relative">
          <iframe
            src="/openkl-technical-report.pdf#toolbar=1&navpanes=0&scrollbar=1"
            title="OpenKL Technical Whitepaper PDF"
            className="w-full h-full border-0"
          />
        </div>

        {/* Bottom Status / Inquiry Bar */}
        <div className="px-5 py-2.5 border-t border-[#1C1C1C] bg-[#0A0A0A] flex flex-wrap items-center justify-between gap-2 text-xs font-mono text-[#8A8A8A]">
          <div className="flex items-center space-x-2">
            <span className="text-[#34D399]">●</span>
            <span>Private Enterprise Benchmark Pilots:</span>
            <a 
              href="mailto:aksel.aghajanyan@aqwel.ai" 
              className="text-[#F5F5F5] hover:text-[#34D399] underline transition"
            >
              aksel.aghajanyan@aqwel.ai
            </a>
          </div>
          <span className="text-[11px] text-[#555]">
            © 2026 Aqwel AI • All Rights Reserved
          </span>
        </div>
      </div>
    </div>
  );
};
