"use client";

import Link from "next/link";
import { useAppStore } from "@/store/store";

export default function ResultsPage() {
  const { translationResult, sourceCode } = useAppStore();

  const handleCopy = (code: string) => {
    navigator.clipboard.writeText(code);
  };

  if (!translationResult) {
    return (
      <div className="bg-gray-900 text-white min-h-screen flex flex-col items-center justify-center p-4">
        <h1 className="text-2xl font-bold mb-4">No result found</h1>
        <p className="text-gray-400 mb-8">Please go back and perform a translation first.</p>
        <Link href="/" className="bg-blue-600 hover:bg-blue-700 text-white font-bold py-2 px-4 rounded-md">← Back to editor</Link>
      </div>
    );
  }

  return (
    <div className="bg-gray-900 text-white min-h-screen flex flex-col p-4">
      <header className="flex items-center justify-between text-2xl font-bold py-4">
        <Link href="/" className="text-sm bg-gray-700 hover:bg-gray-600 p-2 rounded-md">← Back to editor</Link>
        <h1>Results</h1>
        <div /> {/* Spacer */}
      </header>

      <main className="flex-grow grid grid-cols-1 md:grid-cols-2 gap-4">
        {/* Left Column */}
        <div className="flex flex-col gap-4">
          {/* Translation Output */}
          <div className="bg-gray-800 rounded-md p-4 flex flex-col">
            <h2 className="text-lg font-semibold mb-2">Translation Output</h2>
            <div className="flex-grow bg-gray-700 p-4 rounded-md font-mono text-sm overflow-auto">
              <pre><code>{translationResult.translated}</code></pre>
            </div>
            <button onClick={() => handleCopy(translationResult.translated)} className="mt-2 bg-gray-600 hover:bg-gray-700 text-white font-bold py-2 px-4 rounded-md self-end">Copy</button>
          </div>

          {/* Original Source */}
          <div className="bg-gray-800 rounded-md p-4 flex flex-col">
            <h2 className="text-lg font-semibold mb-2">Original Source</h2>
            <div className="flex-grow bg-gray-700 p-4 rounded-md font-mono text-sm overflow-auto">
              <pre><code>{sourceCode}</code></pre>
            </div>
          </div>
        </div>

        {/* Right Column */}
        <div className="flex flex-col gap-4">
          {/* Run Details */}
          <div className="bg-gray-800 rounded-md p-4">
            <h2 className="text-lg font-semibold mb-2">Run Details</h2>
            <ul className="space-y-2 text-sm">
              <li><strong>Detected source:</strong> {translationResult.detected_lang}</li>
              <li><strong>Target language:</strong> {translationResult.target_lang}</li>
              <li><strong>Model:</strong> {translationResult.model}</li>
              <li><strong>Run ID:</strong> {translationResult.run_id}</li>
              <li><strong>Duration:</strong> {translationResult.duration_ms}ms</li>
            </ul>
          </div>

          {/* Verification & Bug Analysis (Mocked) */}
          <div className="bg-gray-800 rounded-md p-4">
            <h2 className="text-lg font-semibold mb-2">Verification & Bug Analysis</h2>
            <ul className="space-y-2 text-sm">
              <li><strong>[✓] Compile/Import:</strong> pass</li>
              <li><strong>[✗] Unit Tests:</strong> fail - Mock Assertion Error</li>
              <li><strong>[✓] API Parity:</strong> pass</li>
            </ul>
          </div>
        </div>
      </main>
    </div>
  );
}