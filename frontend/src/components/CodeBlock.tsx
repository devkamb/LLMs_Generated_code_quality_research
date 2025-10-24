"use client";

import SyntaxHighlighter from 'react-syntax-highlighter/dist/esm/light';
import python from 'react-syntax-highlighter/dist/esm/languages/hljs/python';
import javascript from 'react-syntax-highlighter/dist/esm/languages/hljs/javascript';
import typescript from 'react-syntax-highlighter/dist/esm/languages/hljs/typescript';
import { vs2015 } from 'react-syntax-highlighter/dist/esm/styles/hljs';

// Register only the languages we need
SyntaxHighlighter.registerLanguage('python', python);
SyntaxHighlighter.registerLanguage('javascript', javascript);
SyntaxHighlighter.registerLanguage('typescript', typescript);

interface CodeBlockProps {
  code: string;
  language?: string;
  showLineNumbers?: boolean;
  maxHeight?: string;
  className?: string;
}

// Map framework names to language identifiers
const getLanguageId = (framework: string | null | undefined): string => {
  if (!framework) return "python";
  const fw = framework.toLowerCase();
  if (fw.includes("python") || fw.includes("pytorch") || fw.includes("jax") || fw.includes("tensorflow") || fw.includes("scikit")) return "python";
  if (fw.includes("javascript") || fw.includes("js")) return "javascript";
  if (fw.includes("typescript") || fw.includes("ts")) return "typescript";
  return "python"; // default
};

export default function CodeBlock({ 
  code, 
  language, 
  showLineNumbers = true, 
  maxHeight,
  className = "" 
}: CodeBlockProps) {
  return (
    <div className={`rounded-xl overflow-hidden ${className}`}>
      <SyntaxHighlighter
        language={getLanguageId(language)}
        style={vs2015}
        customStyle={{
          margin: 0,
          padding: '1rem',
          fontSize: '0.875rem',
          lineHeight: '1.5',
          maxHeight: maxHeight || 'none',
          overflow: 'auto',
        }}
        showLineNumbers={showLineNumbers}
        wrapLines
      >
        {code}
      </SyntaxHighlighter>
    </div>
  );
}
