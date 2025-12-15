"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import type { TranslateResponse } from "@/lib/api";
import SyntaxHighlighter from 'react-syntax-highlighter/dist/esm/light';
import python from 'react-syntax-highlighter/dist/esm/languages/hljs/python';
import javascript from 'react-syntax-highlighter/dist/esm/languages/hljs/javascript';
import typescript from 'react-syntax-highlighter/dist/esm/languages/hljs/typescript';
import { vs2015 } from 'react-syntax-highlighter/dist/esm/styles/hljs';

// Register only the languages we need
SyntaxHighlighter.registerLanguage('python', python);
SyntaxHighlighter.registerLanguage('javascript', javascript);
SyntaxHighlighter.registerLanguage('typescript', typescript);

interface TranslationResultProps {
  result: TranslateResponse;
  originalCode: string;
}

// Map framework names to Prism language identifiers
const getLanguageId = (framework: string | null | undefined): string => {
  if (!framework) return "python";
  const fw = framework.toLowerCase();
  if (fw.includes("python") || fw.includes("pytorch") || fw.includes("jax") || fw.includes("tensorflow")) return "python";
  if (fw.includes("javascript") || fw.includes("js")) return "javascript";
  if (fw.includes("typescript") || fw.includes("ts")) return "typescript";
  if (fw.includes("java")) return "java";
  if (fw.includes("c++") || fw.includes("cpp")) return "cpp";
  if (fw.includes("go")) return "go";
  if (fw.includes("rust")) return "rust";
  if (fw.includes("scikit")) return "python";
  return "python"; // default
};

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
          <span className="text-gray-400">Temperature:</span>
          <span className="font-mono text-purple-300">{result.temperature}</span>
        </div>
      </div>

      {/* Side-by-side code display */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Original Code */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-white">
              Original ({result.source_framework || "Unknown"})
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
          <div className="relative rounded-xl overflow-hidden border border-white/10">
            <SyntaxHighlighter
              language={getLanguageId(result.source_framework)}
              style={vs2015}
              customStyle={{
                margin: 0,
                padding: '1rem',
                background: 'rgba(0, 0, 0, 0.4)',
                backdropFilter: 'blur(8px)',
                fontSize: '0.875rem',
                lineHeight: '1.5',
                borderRadius: '0.75rem',
              }}
              showLineNumbers
              wrapLines
            >
              {originalCode}
            </SyntaxHighlighter>
          </div>
        </div>

        {/* Translated Code */}
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <h3 className="text-lg font-semibold text-white">
              Translated ({result.target_framework})
            </h3>
            <button
              onClick={() => handleCopy(result.generated_code, setCopiedTranslated)}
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
          <div className="relative rounded-xl overflow-hidden border border-purple-500/30">
            <SyntaxHighlighter
              language={getLanguageId(result.target_framework)}
              style={vs2015}
              customStyle={{
                margin: 0,
                padding: '1rem',
                background: 'linear-gradient(to bottom right, rgba(168, 85, 247, 0.1), rgba(236, 72, 153, 0.1))',
                backdropFilter: 'blur(8px)',
                fontSize: '0.875rem',
                lineHeight: '1.5',
                borderRadius: '0.75rem',
              }}
              showLineNumbers
              wrapLines
            >
              {result.generated_code}
            </SyntaxHighlighter>
          </div>
        </div>
      </div>
    </div>
  );
}
