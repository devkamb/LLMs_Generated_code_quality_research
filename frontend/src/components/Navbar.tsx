'use client'

import Link from "next/link";
import { Button } from "@/components/ui/button";
import { useAppStore } from "@/store/store";
import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar";

export default function Navbar() {
  const { isAuthenticated, user, logout } = useAppStore();

  return (
    <header className="flex items-center justify-between p-4 bg-white shadow-md">
      <Link href="/" className="text-2xl font-bold text-gray-800">
        Code Translator
      </Link>
      <nav>
        {isAuthenticated ? (
          <div className="flex items-center gap-4">
            <Avatar>
              <AvatarImage src="" alt="user avatar" />
              <AvatarFallback>{user?.full_name?.[0] || user?.email?.[0]}</AvatarFallback>
            </Avatar>
            <span>{user?.full_name || user?.email}</span>
            <Button onClick={logout} variant="outline">
              Logout
            </Button>
          </div>
        ) : (
          <Button asChild>
            <Link href="/login">Login</Link>
          </Button>
        )}
      </nav>
    </header>
  )
}
