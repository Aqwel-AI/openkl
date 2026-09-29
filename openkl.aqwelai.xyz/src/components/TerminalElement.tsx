import React, { useState } from 'react';
import { Terminal, Copy, Check, Info } from 'lucide-react';

export const TerminalElement: React.FC = () => {
  const [copied, setCopied] = useState(false);

  const command = 'pip install openkl';

  const handleCopy = () => {
    navigator.clipboard.writeText(command);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <section className="relative py-20 px-4 sm:px-6 lg:px-8 border-t border-[#1C1C1C] bg-[#050505]">
      <div className="max-w-4xl mx-auto">
        {/* Terminal Window */}
        <div className="bg-[#0A0A0A] border border-[#222222] rounded-lg overflow-hidden shadow-2xl">
          {/* Terminal Title Bar */}
          <div className="px-4 py-3 bg-[#0E0E0E] border-b border-[#1E1E1E] flex items-center justify-between">
            <div className="flex items-center space-x-2">
              <div className="w-2.5 h-2.5 rounded-full bg-[#2A2A2A]"></div>
              <div className="w-2.5 h-2.5 rounded-full bg-[#2A2A2A]"></div>
              <div className="w-2.5 h-2.5 rounded-full bg-[#2A2A2A]"></div>
              <span className="font-mono text-xs text-[#8A8A8A] ml-2 flex items-center space-x-1.5">
                <Terminal className="w-3.5 h-3.5 text-[#34D399]" />
                <span>openkl-dev-terminal</span>
              </span>
            </div>

            <button
              onClick={handleCopy}
              className="flex items-center space-x-1.5 px-2 py-1 bg-[#141414] hover:bg-[#1E1E1E] border border-[#2A2A2A] rounded text-[11px] font-mono text-[#8A8A8A] hover:text-[#F5F5F5] transition cursor-pointer"
              title="Copy Command"
            >
              {copied ? (
                <>
                  <Check className="w-3 h-3 text-[#34D399]" />
                  <span className="text-[#34D399]">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3 h-3" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>

          {/* Terminal Console Output */}
          <div className="p-6 font-mono text-xs sm:text-sm text-[#CCCCCC] leading-relaxed bg-[#060606] space-y-2">
            <div className="flex items-center space-x-2 text-[#F5F5F5]">
              <span className="text-[#34D399] font-bold">$</span>
              <span>pip install openkl</span>
            </div>

            <div className="text-[#666666] pt-1">
              &gt; resolving packages from private research channel...
            </div>
            <div className="text-[#34D399]">
              &gt; development build [v0.1.0-alpha.preview]
            </div>
            <div className="text-[#AAAAAA]">
              &gt; initializing core systems layer... [OK]
            </div>
            <div className="text-[#AAAAAA]">
              &gt; initializing 64-byte aligned memory arenas... [OK]
            </div>
            <div className="text-[#AAAAAA]">
              &gt; registering SIMD compute kernels (AVX-512 / NEON)... [OK]
            </div>
            <div className="text-[#F5F5F5] pt-2 font-semibold flex items-center space-x-2">
              <span className="text-[#34D399]">●</span>
              <span>OPENKL INITIALIZED</span>
              <span className="text-xs text-[#8A8A8A] font-normal">
                (Experimental Data Infrastructure Substrate)
              </span>
            </div>
          </div>

          {/* Explicit Conceptual Disclaimer Banner */}
          <div className="px-5 py-3 bg-[#0D0D0D] border-t border-[#1C1C1C] flex items-center space-x-2 font-mono text-[11px] text-[#777777]">
            <Info className="w-3.5 h-3.5 text-[#34D399] shrink-0" />
            <span>
              CONCEPTUAL PREVIEW: OpenKL is currently in active private research & development. Public PyPI distribution will launch alongside the open-source peer review release.
            </span>
          </div>
        </div>
      </div>
    </section>
  );
};
