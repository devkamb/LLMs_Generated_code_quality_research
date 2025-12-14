'use client';

import { useState, useEffect } from 'react';
import { useRouter, useParams } from 'next/navigation';
import { useAppStore } from '@/store/store';
import { useToast } from '@/components/Toast';
import { Building2, UserPlus, Check, X, Loader2, AlertCircle } from 'lucide-react';
import Link from 'next/link';

export default function JoinOrganizationPage() {
  const router = useRouter();
  const params = useParams();
  const code = params.code as string;
  const { isAuthenticated, token } = useAppStore();
  const toast = useToast();

  const [isLoading, setIsLoading] = useState(true);
  const [isJoining, setIsJoining] = useState(false);
  const [inviteInfo, setInviteInfo] = useState<{
    organization_name: string;
    role: string;
    valid: boolean;
    error?: string;
  } | null>(null);

  useEffect(() => {
    if (!isAuthenticated) {
      // Redirect to login and come back after
      sessionStorage.setItem('join_code_redirect', `/join/${code}`);
      router.push('/login');
      return;
    }

    fetchInviteInfo();
  }, [isAuthenticated, code, router]);

  const fetchInviteInfo = async () => {
    if (!token) return;

    setIsLoading(true);
    try {
      const response = await fetch(
        `${process.env.NEXT_PUBLIC_API_URL || 'https://code-translation-api-283805296028.us-central1.run.app/api/v1'}/organizations/join/${code}/info`,
        {
          headers: { Authorization: `Bearer ${token}` }
        }
      );

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Failed to fetch invite information');
      }

      const data = await response.json();
      setInviteInfo(data);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Invalid or expired invitation';
      setInviteInfo({
        organization_name: '',
        role: '',
        valid: false,
        error: message
      });
    } finally {
      setIsLoading(false);
    }
  };

  const handleJoin = async () => {
    if (!token || !inviteInfo?.valid) return;

    setIsJoining(true);
    try {
      const response = await fetch(
        `${process.env.NEXT_PUBLIC_API_URL || 'https://code-translation-api-283805296028.us-central1.run.app/api/v1'}/organizations/join/${code}`,
        {
          method: 'POST',
          headers: { Authorization: `Bearer ${token}` }
        }
      );

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Failed to join organization');
      }

      const data = await response.json();
      toast.success(`Successfully joined ${inviteInfo.organization_name}!`);
      router.push(`/organizations/${data.organization_id}`);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to join organization';
      toast.error(message);
    } finally {
      setIsJoining(false);
    }
  };

  const handleDecline = () => {
    toast.info('Invitation declined');
    router.push('/');
  };

  if (!isAuthenticated) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-8 text-center">
          <Loader2 className="w-12 h-12 text-purple-400 animate-spin mx-auto mb-4" />
          <p className="text-white/60">Loading invitation...</p>
        </div>
      </div>
    );
  }

  if (!inviteInfo?.valid) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-4">
        <div className="backdrop-blur-sm bg-white/5 border border-red-500/30 rounded-xl p-8 max-w-md w-full text-center">
          <div className="w-16 h-16 bg-red-500/20 rounded-full flex items-center justify-center mx-auto mb-4">
            <AlertCircle className="w-8 h-8 text-red-400" />
          </div>
          <h1 className="text-2xl font-bold text-white mb-2">Invalid Invitation</h1>
          <p className="text-white/60 mb-6">
            {inviteInfo?.error || 'This invitation link is invalid or has expired.'}
          </p>
          <Link
            href="/"
            className="inline-block px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg font-semibold hover:shadow-lg transition-all"
          >
            Go to Home
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 p-4">
      <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-8 max-w-md w-full">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="w-16 h-16 bg-gradient-to-br from-purple-500 to-pink-500 rounded-full flex items-center justify-center mx-auto mb-4">
            <Building2 className="w-8 h-8 text-white" />
          </div>
          <h1 className="text-2xl font-bold text-white mb-2">Organization Invitation</h1>
          <p className="text-white/60">You've been invited to join an organization</p>
        </div>

        {/* Invite Details */}
        <div className="backdrop-blur-sm bg-white/10 border border-white/20 rounded-xl p-6 mb-6">
          <div className="text-center">
            <p className="text-white/60 text-sm mb-2">Join</p>
            <h2 className="text-2xl font-bold text-white mb-4">
              {inviteInfo.organization_name}
            </h2>
            <div className="inline-flex items-center gap-2 px-4 py-2 bg-purple-500/20 text-purple-300 rounded-full text-sm">
              <UserPlus className="w-4 h-4" />
              <span>as {inviteInfo.role}</span>
            </div>
          </div>
        </div>

        {/* Action Buttons */}
        <div className="space-y-3">
          <button
            onClick={handleJoin}
            disabled={isJoining}
            className="w-full flex items-center justify-center gap-2 px-6 py-4 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg font-semibold hover:shadow-lg transition-all disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isJoining ? (
              <>
                <Loader2 className="w-5 h-5 animate-spin" />
                <span>Joining...</span>
              </>
            ) : (
              <>
                <Check className="w-5 h-5" />
                <span>Accept & Join Organization</span>
              </>
            )}
          </button>

          <button
            onClick={handleDecline}
            disabled={isJoining}
            className="w-full flex items-center justify-center gap-2 px-6 py-4 bg-white/10 text-white rounded-lg hover:bg-white/20 transition-colors disabled:opacity-50"
          >
            <X className="w-5 h-5" />
            <span>Decline</span>
          </button>
        </div>

        {/* Footer */}
        <p className="text-white/40 text-xs text-center mt-6">
          By joining, you agree to collaborate with the organization members.
        </p>
      </div>
    </div>
  );
}
