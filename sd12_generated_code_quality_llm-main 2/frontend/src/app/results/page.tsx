"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { ArrowLeft, Code2, Copy, CheckCircle2, XCircle, Clock, Zap, FileCode, AlertCircle } from "lucide-react";
import { useState, useEffect } from "react";
import { getLLMInfo } from "@/lib/llm-info";
import CodeBlock from "@/components/CodeBlock";

interface TranslationResult {
  translated: string;
  detected_lang: string;
  target_lang: string;
  model: string;
  run_id: string;
  duration_ms: number;
}

export default function ResultsPage() {
  const router = useRouter();
  const { isAuthenticated } = useAppStore();
  const [translationResult, setTranslationResult] = useState<TranslationResult | null>(null);
  const [sourceCode, setSourceCode] = useState<string>("");
  const [copiedTranslated, setCopiedTranslated] = useState(false);
  const [copiedOriginal, setCopiedOriginal] = useState(false);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push("/login");
      return;
    }

    // Try to get translation data from localStorage (set by history page)
    const storedData = localStorage.getItem("viewTranslation");
    if (storedData) {
      const data = JSON.parse(storedData);
      setTranslationResult(data.translationResult);
      setSourceCode(data.sourceCode);
      // Clear after reading
      localStorage.removeItem("viewTranslation");
    }
  }, [isAuthenticated, router]);

  const handleCopy = (code: string, type: 'translated' | 'original') => {
    navigator.clipboard.writeText(code);
    if (type === 'translated') {
      setCopiedTranslated(true);
      setTimeout(() => setCopiedTranslated(false), 2000);
    } else {
      setCopiedOriginal(true);
      setTimeout(() => setCopiedOriginal(false), 2000);
    }
  };

  if (!translationResult) {
    return (
      <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen flex flex-col items-center justify-center p-4">
        <div className="backdrop-blur-sm bg-white/10 border border-white/20 rounded-2xl p-12 text-center max-w-md">
          <AlertCircle className="w-16 h-16 text-purple-400 mx-auto mb-4" />
          <h1 className="text-3xl font-bold text-white mb-4">No Results Found</h1>
          <p className="text-purple-200 mb-8">Please go back and perform a translation first.</p>
          <Link 
            href="/" 
            className="inline-flex items-center gap-2 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold py-3 px-6 rounded-lg transition-all duration-200 shadow-lg shadow-purple-500/25"
          >
            <ArrowLeft className="w-5 h-5" />
            Back to Editor
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen flex flex-col">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <Link 
              href="/" 
              className="flex items-center gap-2 px-4 py-2 text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
            >
              <ArrowLeft className="w-5 h-5" />
              Back to Editor
            </Link>
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                <Code2 className="w-5 h-5 text-white" />
              </div>
              <h1 className="text-2xl font-bold text-white">Translation Results</h1>
            </div>
            <div className="w-[140px]" /> {/* Spacer for centering */}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-grow container mx-auto px-4 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Column - Translation Output */}
          <div className="lg:col-span-2 flex flex-col gap-6">
            {/* Translation Output */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl overflow-hidden">
              <div className="p-4 border-b border-white/10 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <FileCode className="w-5 h-5 text-green-400" />
                  <h2 className="text-lg font-semibold text-white">Translated Code</h2>
                </div>
                <button
                  onClick={() => handleCopy(translationResult.translated, 'translated')}
                  className="flex items-center gap-2 px-3 py-1.5 bg-white/10 hover:bg-white/20 text-white rounded-lg transition-colors text-sm"
                >
                  {copiedTranslated ? (
                    <>
                      <CheckCircle2 className="w-4 h-4 text-green-400" />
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
              <div className="overflow-hidden">
                <CodeBlock 
                  code={translationResult.translated} 
                  language={translationResult.target_lang}
                  showLineNumbers={true}
                  maxHeight="400px"
                  className="border-0"
                />
              </div>
            </div>

            {/* Original Source */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl overflow-hidden">
              <div className="p-4 border-b border-white/10 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <FileCode className="w-5 h-5 text-purple-400" />
                  <h2 className="text-lg font-semibold text-white">Original Source</h2>
                </div>
                <button
                  onClick={() => handleCopy(sourceCode, 'original')}
                  className="flex items-center gap-2 px-3 py-1.5 bg-white/10 hover:bg-white/20 text-white rounded-lg transition-colors text-sm"
                >
                  {copiedOriginal ? (
                    <>
                      <CheckCircle2 className="w-4 h-4 text-green-400" />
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
              <div className="overflow-hidden">
                <CodeBlock 
                  code={sourceCode} 
                  language={translationResult.detected_lang}
                  showLineNumbers={true}
                  maxHeight="400px"
                  className="border-0"
                />
              </div>
            </div>
          </div>

          {/* Right Column - Details */}
          <div className="flex flex-col gap-6">
            {/* Run Details */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
              <div className="flex items-center gap-2 mb-4">
                <Zap className="w-5 h-5 text-yellow-400" />
                <h2 className="text-lg font-semibold text-white">Run Details</h2>
              </div>
              <div className="space-y-3 text-sm">
                <div className="flex justify-between items-center pb-3 border-b border-white/10">
                  <span className="text-white/60">Detected Source:</span>
                  <span className="px-2 py-1 bg-purple-500/20 text-purple-300 rounded font-medium">
                    {translationResult.detected_lang}
                  </span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-white/10">
                  <span className="text-white/60">Target Language:</span>
                  <span className="px-2 py-1 bg-pink-500/20 text-pink-300 rounded font-medium">
                    {translationResult.target_lang}
                  </span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-white/10">
                  <span className="text-white/60">Model:</span>
                  <span className="text-white font-medium">{translationResult.model}</span>
                </div>
                <div className="flex justify-between items-center pb-3 border-b border-white/10">
                  <span className="text-white/60">Run ID:</span>
                  <span className="text-white/80 font-mono text-xs">{translationResult.run_id}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-white/60 flex items-center gap-1">
                    <Clock className="w-4 h-4" />
                    Duration:
                  </span>
                  <span className="text-white font-medium">{translationResult.duration_ms}ms</span>
                </div>
              </div>
            </div>

            {/* Verification & Bug Analysis */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
              <h2 className="text-lg font-semibold text-white mb-4">Verification Status</h2>
              <div className="space-y-3 text-sm">
                <div className="flex items-center gap-3 p-3 bg-green-500/10 border border-green-500/20 rounded-lg">
                  <CheckCircle2 className="w-5 h-5 text-green-400 flex-shrink-0" />
                  <div>
                    <div className="text-white font-medium">Compile/Import</div>
                    <div className="text-green-300 text-xs">Passed successfully</div>
                  </div>
                </div>
                <div className="flex items-center gap-3 p-3 bg-red-500/10 border border-red-500/20 rounded-lg">
                  <XCircle className="w-5 h-5 text-red-400 flex-shrink-0" />
                  <div>
                    <div className="text-white font-medium">Unit Tests</div>
                    <div className="text-red-300 text-xs">Mock Assertion Error</div>
                  </div>
                </div>
                <div className="flex items-center gap-3 p-3 bg-green-500/10 border border-green-500/20 rounded-lg">
                  <CheckCircle2 className="w-5 h-5 text-green-400 flex-shrink-0" />
                  <div>
                    <div className="text-white font-medium">API Parity</div>
                    <div className="text-green-300 text-xs">Passed successfully</div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="backdrop-blur-sm bg-white/5 border-t border-white/10 py-4 mt-8">
        <div className="container mx-auto px-4 text-center text-sm text-white/60">
          <p>Powered by {getLLMInfo().name} • Iowa State University COMS 4020</p>
        </div>
      </footer>
    </div>
  );
}