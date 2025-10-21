"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import type { TranslateResponse } from "@/lib/api";

interface TranslationResultProps {
  result: TranslateResponse;
  originalCode: string;
}

export default function TranslationResult({ result, originalCode }: TranslationResultProps) {
  const [copiedOriginal, setCopiedOriginal] = useState(false);
  const [copiedTranslated, setCopiedTranslated] = useState(false);

  const handleCopy = async (text: string, setCopied: (val: boolean) => void) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error("Failed to copy:", err);
    }
  };

  return (
    <div className="space-y-6">
      {/* Metadata */}
      <div className="flex flex-wrap gap-4 text-sm text-gray-300">
        <div className="flex items-center gap-2">
          <span className="text-gray-400">Model:</span>
          <span className="font-mono text-purple-300">{result.model}</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-gray-400">Duration:</span>
          <span className="font-mono text-purple-300">{result.duration_ms}ms</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-gray-400">Run ID:</span>
          <span className="font-mono text-xs text-gray-400">{result.run_id.slice(0, 8)}</span>
        </div>
      </div>

      {/* Side-by-side code display */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Original Code */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-white">
              Original ({result.detected_lang})
            </h3>
            <button
              onClick={() => handleCopy(originalCode, setCopiedOriginal)}
              className="flex items-center gap-2 px-3 py-1.5 text-sm text-gray-300 hover:text-white transition-colors rounded-lg hover:bg-white/10"
            >
              {copiedOriginal ? (
                <>
                  <Check className="w-4 h-4" />
                  Copied!
                </>
              ) : (
                <>
                  <Copy className="w-4 h-4" />
                  Copy
                </>
              )}
            </button>
          </div>
          <div className="relative">
            <pre className="p-4 rounded-xl bg-black/40 backdrop-blur-sm border border-white/10 overflow-x-auto">
              <code className="text-sm text-gray-200 font-mono leading-relaxed">
                {originalCode}
              </code>
            </pre>
          </div>
        </div>

        {/* Translated Code */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-white">
              Translated ({result.target_lang})
            </h3>
            <button
              onClick={() => handleCopy(result.translated, setCopiedTranslated)}
              className="flex items-center gap-2 px-3 py-1.5 text-sm text-gray-300 hover:text-white transition-colors rounded-lg hover:bg-white/10"
            >
              {copiedTranslated ? (
                <>
                  <Check className="w-4 h-4" />
                  Copied!
                </>
              ) : (
                <>
                  <Copy className="w-4 h-4" />
                  Copy
                </>
              )}
            </button>
          </div>
          <div className="relative">
            <pre className="p-4 rounded-xl bg-gradient-to-br from-purple-500/10 to-pink-500/10 backdrop-blur-sm border border-purple-500/30 overflow-x-auto">
              <code className="text-sm text-gray-100 font-mono leading-relaxed">
                {result.translated}
              </code>
            </pre>
          </div>
        </div>
      </div>
    </div>
  );
}
