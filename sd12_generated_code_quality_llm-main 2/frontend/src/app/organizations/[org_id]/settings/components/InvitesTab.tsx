import { Mail, UserPlus, LinkIcon, Loader2, Copy, Check, Trash2 } from 'lucide-react';
import { InviteLink } from '@/lib/api';

interface InvitesTabProps {
  newInviteEmail: string;
  setNewInviteEmail: (email: string) => void;
  newInviteRole: 'admin' | 'member';
  setNewInviteRole: (role: 'admin' | 'member') => void;
  isCreatingInvite: boolean;
  inviteLinks: InviteLink[];
  isLoadingInvites: boolean;
  copiedInvite: string | null;
  onInviteByEmail: () => void;
  onGenerateLink: () => void;
  onCopyLink: (code: string) => void;
  onDeleteLink: (id: string) => void;
}

export default function InvitesTab({
  newInviteEmail,
  setNewInviteEmail,
  newInviteRole,
  setNewInviteRole,
  isCreatingInvite,
  inviteLinks,
  isLoadingInvites,
  copiedInvite,
  onInviteByEmail,
  onGenerateLink,
  onCopyLink,
  onDeleteLink
}: InvitesTabProps) {
  return (
    <div className="space-y-6">
      {/* Invite by Email */}
      <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
        <h2 className="text-xl font-bold text-white mb-6 flex items-center gap-2">
          <Mail className="w-5 h-5" />
          Invite by Email
        </h2>

        <div className="flex flex-col sm:flex-row gap-4">
          <div className="flex-1">
            <input
              type="email"
              value={newInviteEmail}
              onChange={(e) => setNewInviteEmail(e.target.value)}
              placeholder="colleague@company.com"
              className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
            />
          </div>
          <select
            value={newInviteRole}
            onChange={(e) => setNewInviteRole(e.target.value as 'admin' | 'member')}
            className="bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
          >
            <option value="member" className="bg-slate-800">
              Member
            </option>
            <option value="admin" className="bg-slate-800">
              Admin
            </option>
          </select>
          <button
            onClick={onInviteByEmail}
            disabled={isCreatingInvite || !newInviteEmail.trim()}
            className="flex items-center justify-center gap-2 px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg font-semibold hover:shadow-lg transition-all disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isCreatingInvite ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <UserPlus className="w-4 h-4" />
            )}
            Send Invite
          </button>
        </div>
      </div>

      {/* Invite Links */}
      <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
        <div className="flex items-center justify-between mb-6">
          <h2 className="text-xl font-bold text-white flex items-center gap-2">
            <LinkIcon className="w-5 h-5" />
            Invite Links
          </h2>
          <button
            onClick={onGenerateLink}
            disabled={isCreatingInvite}
            className="flex items-center gap-2 px-4 py-2 bg-white/10 hover:bg-white/20 text-white rounded-lg transition-colors"
          >
            {isCreatingInvite ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <LinkIcon className="w-4 h-4" />
            )}
            Generate Link
          </button>
        </div>

        {isLoadingInvites ? (
          <div className="flex items-center justify-center py-12">
            <Loader2 className="w-8 h-8 text-purple-400 animate-spin" />
          </div>
        ) : inviteLinks.length === 0 ? (
          <div className="text-center py-12">
            <LinkIcon className="w-12 h-12 text-white/40 mx-auto mb-4" />
            <p className="text-white/60">No active invite links</p>
            <p className="text-white/40 text-sm mt-1">
              Generate a link to share with your team
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {inviteLinks.map((invite) => (
              <div
                key={invite.id}
                className="flex items-center justify-between p-4 bg-white/5 rounded-lg"
              >
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 mb-1">
                    <code className="text-purple-300 text-sm font-mono truncate">
                      {`${window.location.origin}/join/${invite.code}`}
                    </code>
                  </div>
                  <div className="flex items-center gap-4 text-white/50 text-xs">
                    <span>
                      Uses: {invite.uses}
                      {invite.max_uses ? `/${invite.max_uses}` : ''}
                    </span>
                    {invite.expires_at && (
                      <span>
                        Expires: {new Date(invite.expires_at).toLocaleDateString()}
                      </span>
                    )}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => onCopyLink(invite.code)}
                    className="p-2 hover:bg-white/10 rounded-lg transition-colors"
                  >
                    {copiedInvite === invite.code ? (
                      <Check className="w-4 h-4 text-green-400" />
                    ) : (
                      <Copy className="w-4 h-4 text-white/60" />
                    )}
                  </button>
                  <button
                    onClick={() => onDeleteLink(invite.id)}
                    className="p-2 hover:bg-red-500/10 rounded-lg transition-colors"
                  >
                    <Trash2 className="w-4 h-4 text-red-400" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}