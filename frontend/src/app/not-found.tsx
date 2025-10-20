import Link from "next/link";

export default function NotFound() {
  return (
    <div className="bg-bg text-text min-h-screen flex flex-col items-center justify-center p-4">
      <h1 className="text-2xl font-bold mb-4">Page Not Found</h1>
      <p className="text-muted mb-8">Could not find the requested page.</p>
      <Link href="/" className="bg-primary hover:bg-blue-700 text-white font-bold py-2 px-4 rounded-md">
        Go Home
      </Link>
    </div>
  );
}
