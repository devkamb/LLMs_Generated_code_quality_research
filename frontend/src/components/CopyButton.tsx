
"use client";

import React, { useState } from 'react';

interface CopyButtonProps {
  textToCopy: string;
  className?: string;
}

export const CopyButton: React.FC<CopyButtonProps> = ({ textToCopy, className = '' }) => {
  const [isCopied, setIsCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(textToCopy);
      setIsCopied(true);
      // Here we will trigger a toast notification.
      setTimeout(() => setIsCopied(false), 2000);
    } catch (err) {
      console.error('Failed to copy text: ', err);
      // Here we will trigger an error toast notification.
    }
  };

  return (
    <button
      onClick={handleCopy}
      className={`bg-surface-2 hover:bg-surface text-text font-bold py-2 px-4 rounded-md text-sm ${className}`}
      disabled={isCopied}
    >
      {isCopied ? 'Copied!' : 'Copy'}
    </button>
  );
};

export default CopyButton;
