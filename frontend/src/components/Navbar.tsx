'use client'

import Link from "next/link";
import { Button } from "@/components/ui/button";
import { useAppStore } from "@/store/store";
import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { useEffect, useState } from "react";
import { getRateLimitInfo, RateLimitInfo } from "@/lib/api";

export default function Navbar() {
  const { isAuthenticated, user, logout, token } = useAppStore();
  const [rateLimitInfo, setRateLimitInfo] = useState<RateLimitInfo | null>(null);

  useEffect(() => {
    if (isAuthenticated && token) {
      getRateLimitInfo(token)
        .then(setRateLimitInfo)
        .catch(console.error);
    }
  }, [isAuthenticated, token]);

  const getTierBadgeVariant = (tier: string) => {
    return tier === "premium" ? "default" : "secondary";
  };

  return (
    <header className="flex items-center justify-between p-4 bg-white shadow-md">
      <Link href="/" className="text-2xl font-bold text-gray-800">
        Migrately
      </Link>
      <nav>
        {isAuthenticated ? (
          <div className="flex items-center gap-4">
            {rateLimitInfo && (
              <div className="flex flex-col items-end gap-1 text-sm">
                <div className="flex items-center gap-2">
                  <Badge variant={getTierBadgeVariant(rateLimitInfo.tier)}>
                    {rateLimitInfo.tier.toUpperCase()}
                  </Badge>
                </div>
                <span className="text-gray-600 text-xs">
                  {rateLimitInfo.tier === "free" 
                    ? `${rateLimitInfo.file.remaining}/${rateLimitInfo.file.limit} translations left today`
                    : "Unlimited translations"}
                </span>
              </div>
            )}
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
