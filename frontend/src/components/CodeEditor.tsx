"use client";

import { useRef, useEffect } from "react";
import SyntaxHighlighter from 'react-syntax-highlighter/dist/esm/light';
import python from 'react-syntax-highlighter/dist/esm/languages/hljs/python';
import { vs2015 } from 'react-syntax-highlighter/dist/esm/styles/hljs';

// Register Python language
SyntaxHighlighter.registerLanguage('python', python);

interface CodeEditorProps {
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  disabled?: boolean;
  className?: string;
  language?: string;
}

export default function CodeEditor({
  value,
  onChange,
  placeholder,
  disabled,
  className = "",
  language = "python"
}: CodeEditorProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const highlightRef = useRef<HTMLDivElement>(null);

  // Sync scroll between textarea and highlight
  const handleScroll = () => {
    if (textareaRef.current && highlightRef.current) {
      highlightRef.current.scrollTop = textareaRef.current.scrollTop;
      highlightRef.current.scrollLeft = textareaRef.current.scrollLeft;
    }
  };

  const getLanguageId = (lang: string | null | undefined): string => {
    if (!lang) return "python";
    const fw = lang.toLowerCase();
    if (fw.includes("python") || fw.includes("pytorch") || fw.includes("jax") || fw.includes("tensorflow") || fw.includes("scikit")) return "python";
    return "python";
  };

  return (
    <div className={`relative ${className}`}>
      {/* Syntax highlighted background - shown when there's content */}
      {value && (
        <div 
          ref={highlightRef}
          className="absolute inset-0 pointer-events-none overflow-hidden"
          style={{ 
            padding: '1.5rem',
          }}
        >
          <SyntaxHighlighter
            language={getLanguageId(language)}
            style={vs2015}
            customStyle={{
              margin: 0,
              padding: 0,
              background: 'transparent',
              fontSize: '0.875rem',
              lineHeight: '1.5',
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace',
              whiteSpace: 'pre-wrap',
              wordBreak: 'break-word',
            }}
            showLineNumbers={false}
            wrapLines={true}
            lineProps={{style: {whiteSpace: 'pre-wrap', wordBreak: 'break-word'}}}
          >
            {value}
          </SyntaxHighlighter>
        </div>
      )}
      
      {/* Editable textarea - transparent text when has content */}
      <textarea
        ref={textareaRef}
        className="relative w-full h-full bg-transparent resize-none font-mono placeholder:text-white/30 focus:outline-none disabled:opacity-50 overflow-auto"
        style={{
          padding: '1.5rem',
          fontSize: '0.875rem',
          lineHeight: '1.5',
          color: value ? 'transparent' : 'white',
          caretColor: 'white',
          WebkitTextFillColor: value ? 'transparent' : 'white',
          fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace',
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-word',
        }}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onScroll={handleScroll}
        disabled={disabled}
        spellCheck={false}
      />
    </div>
  );
}
