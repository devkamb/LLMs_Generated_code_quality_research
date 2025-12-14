import { Users, RefreshCw, Loader2, Crown, Shield, MoreVertical, UserMinus } from 'lucide-react';
import { OrganizationMember as Member, Organization } from '@/lib/api';

interface MembersTabProps {
  members: Member[];
  organization: Organization;
  currentUserId: string;
  isOwner: boolean;
  isLoadingMembers: boolean;
  memberDropdown: string | null;
  setMemberDropdown: (id: string | null) => void;
  onRefresh: () => void;
  onUpdateRole: (memberId: string, role: 'admin' | 'member') => void;
  onRemoveMember: (memberId: string, userId: string) => void;
}

export default function MembersTab({
  members,
  organization,
  currentUserId,
  isOwner,
  isLoadingMembers,
  memberDropdown,
  setMemberDropdown,
  onRefresh,
  onUpdateRole,
  onRemoveMember
}: MembersTabProps) {
  return (
    <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
      <div className="flex items-center justify-between mb-6">
        <h2 className="text-xl font-bold text-white flex items-center gap-2">
          <Users className="w-5 h-5" />
          Members ({members.length})
        </h2>
        <button
          onClick={onRefresh}
          disabled={isLoadingMembers}
          className="p-2 hover:bg-white/10 rounded-lg transition-colors"
        >
          <RefreshCw
            className={`w-5 h-5 text-white/60 ${isLoadingMembers ? 'animate-spin' : ''}`}
          />
        </button>
      </div>

      {isLoadingMembers ? (
        <div className="flex items-center justify-center py-12">
          <Loader2 className="w-8 h-8 text-purple-400 animate-spin" />
        </div>
      ) : members.length === 0 ? (
        <div className="text-center py-12">
          <Users className="w-12 h-12 text-white/40 mx-auto mb-4" />
          <p className="text-white/60">No members found</p>
        </div>
      ) : (
        <div className="space-y-3">
          {members.map((member) => {
            const isCurrentUser = member.user_id === currentUserId;
            const isMemberOwner = member.user_id === organization.owner_id;
            
            const displayName = member.user?.full_name || member.user?.email || 'Unknown User';
            const displayEmail = member.user?.email || `User ${member.user_id.slice(0, 8)}...`;
            const avatarLetter = displayName.charAt(0).toUpperCase();

            return (
              <div
                key={member.id}
                className="flex items-center justify-between p-4 bg-white/5 rounded-lg hover:bg-white/10 transition-colors"
              >
                <div className="flex items-center gap-4">
                  <div className="w-10 h-10 bg-gradient-to-br from-purple-500 to-pink-500 rounded-full flex items-center justify-center text-white font-bold">
                    {avatarLetter}
                  </div>
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-white font-medium">
                        {displayName}
                      </span>
                      {isCurrentUser && (
                        <span className="text-xs text-purple-300 bg-purple-500/20 px-2 py-0.5 rounded">
                          You
                        </span>
                      )}
                    </div>
                    <p className="text-white/50 text-sm">
                      {displayEmail}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-3">
                  {/* Role Badge */}
                  {isMemberOwner ? (
                    <span className="inline-flex items-center gap-1 px-3 py-1 bg-yellow-500/20 text-yellow-300 text-sm rounded-full">
                      <Crown className="w-3 h-3" />
                      Owner
                    </span>
                  ) : member.role === 'admin' ? (
                    <span className="inline-flex items-center gap-1 px-3 py-1 bg-purple-500/20 text-purple-300 text-sm rounded-full">
                      <Shield className="w-3 h-3" />
                      Admin
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 px-3 py-1 bg-blue-500/20 text-blue-300 text-sm rounded-full">
                      <Users className="w-3 h-3" />
                      Member
                    </span>
                  )}

                  {/* Actions Dropdown */}
                  {isOwner && !isMemberOwner && !isCurrentUser && (
                    <div className="relative" data-member-dropdown>
                      <button
                        onClick={() =>
                          setMemberDropdown(
                            memberDropdown === member.id ? null : member.id
                          )
                        }
                        className="p-2 hover:bg-white/10 rounded-lg transition-colors"
                      >
                        <MoreVertical className="w-4 h-4 text-white/60" />
                      </button>

                      {memberDropdown === member.id && (
                        <div className="absolute right-0 top-full mt-1 w-48 bg-slate-800 border border-white/10 rounded-lg shadow-xl z-50 overflow-hidden">
                          {member.role !== 'admin' && (
                            <button
                              onClick={() => onUpdateRole(member.id, 'admin')}
                              className="w-full flex items-center gap-2 px-4 py-3 text-white/80 hover:bg-white/10 transition-colors"
                            >
                              <Shield className="w-4 h-4" />
                              Make Admin
                            </button>
                          )}
                          {member.role === 'admin' && (
                            <button
                              onClick={() => onUpdateRole(member.id, 'member')}
                              className="w-full flex items-center gap-2 px-4 py-3 text-white/80 hover:bg-white/10 transition-colors"
                            >
                              <Users className="w-4 h-4" />
                              Make Member
                            </button>
                          )}
                          <button
                            onClick={() => onRemoveMember(member.id, member.user_id)}
                            className="w-full flex items-center gap-2 px-4 py-3 text-red-400 hover:bg-red-500/10 transition-colors"
                          >
                            <UserMinus className="w-4 h-4" />
                            Remove
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}