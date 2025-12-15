"use client";

import { useEffect } from "react";

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <div className="bg-bg text-text min-h-screen flex flex-col items-center justify-center p-4">
      <h1 className="text-2xl font-bold mb-4">Something went wrong!</h1>
      <p className="text-muted mb-8">{error.message}</p>
      <button
        onClick={() => reset()}
        className="bg-primary hover:bg-blue-700 text-white font-bold py-2 px-4 rounded-md"
      >
        Try again
      </button>
    </div>
  );
}
