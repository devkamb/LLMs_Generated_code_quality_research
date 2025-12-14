'use client';

import { useState, useEffect, useCallback, useRef, Suspense } from 'react';
import { useRouter, useParams, useSearchParams } from 'next/navigation';
import { useAppStore } from '@/store/store';
import { useToast } from '@/components/Toast';
import { Settings, ArrowLeft, Users, Calendar, Shield, UserPlus, AlertTriangle } from 'lucide-react';
import Link from 'next/link';
import { 
  getOrganization,
  updateOrganization,
  deleteOrganization,
  getOrganizationMembers,
  inviteMember,
  updateMemberRole,
  removeMember,
  getInviteLinks,
  createInviteLink,
  deleteInviteLink,
  transferOwnership,
  type Organization,
  type OrganizationMember,
  type InviteLink,
  type SettingsTab
} from '@/lib/api';
import GeneralSettings from './components/GeneralSettings';
import MembersTab from './components/MembersTab';
import InvitesTab from './components/InvitesTab';
import DangerZoneTab from './components/DangerZoneTab';
import TransferOwnershipModal from './components/TransferOwnershipModal';

function OrganizationSettingsContent() {
  const router = useRouter();
  const params = useParams();
  const searchParams = useSearchParams();
  const orgId = params.org_id as string;
  const { isAuthenticated, token, user, logout } = useAppStore();
  const toast = useToast();
  
  const toastRef = useRef(toast);
  const logoutRef = useRef(logout);
  
  useEffect(() => {
    toastRef.current = toast;
    logoutRef.current = logout;
  });

  // State
  const [organization, setOrganization] = useState<Organization | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const [orgName, setOrgName] = useState('');
  const [orgSlug, setOrgSlug] = useState('');
  const [billingEmail, setBillingEmail] = useState('');
  const [members, setMembers] = useState<OrganizationMember[]>([]);
  const [isLoadingMembers, setIsLoadingMembers] = useState(false);
  const [memberDropdown, setMemberDropdown] = useState<string | null>(null);
  const [inviteLinks, setInviteLinks] = useState<InviteLink[]>([]);
  const [isLoadingInvites, setIsLoadingInvites] = useState(false);
  const [isCreatingInvite, setIsCreatingInvite] = useState(false);
  const [newInviteEmail, setNewInviteEmail] = useState('');
  const [newInviteRole, setNewInviteRole] = useState<'admin' | 'member'>('member');
  const [copiedInvite, setCopiedInvite] = useState<string | null>(null);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  const [deleteConfirmText, setDeleteConfirmText] = useState('');
  const [isDeleting, setIsDeleting] = useState(false);
  const [showTransferModal, setShowTransferModal] = useState(false);
  const [transferToUserId, setTransferToUserId] = useState('');
  const [isTransferring, setIsTransferring] = useState(false);
  const [activeTab, setActiveTab] = useState<SettingsTab>('general');
  const [hasCheckedAuth, setHasCheckedAuth] = useState(false);
  
  const hasFetchedRef = useRef(false);

  const isOwner = organization?.owner_id === user?.id;
  const isAdmin = members.find(m => m.user_id === user?.id)?.role === 'admin' || isOwner;

  // Auth check
  useEffect(() => {
    const timer = setTimeout(() => {
      setHasCheckedAuth(true);
      if (!isAuthenticated || !token) {
        router.push('/login');
      }
    }, 100);
    return () => clearTimeout(timer);
  }, [isAuthenticated, token, router]);

  // Close dropdowns
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      const target = e.target as HTMLElement;
      if (!target.closest('[data-member-dropdown]')) {
        setMemberDropdown(null);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Fetch functions
  const fetchOrganization = useCallback(async () => {
    if (!token || !orgId) return;
    setIsLoading(true);
    try {
      const data = await getOrganization(token, orgId);
      setOrganization(data);
      setOrgName(data.name);
      setOrgSlug(data.slug);
      setBillingEmail(data.billing_email || '');
    } catch (error) {
      if (error instanceof Error) {
        if (error.message.includes('401')) {
          logoutRef.current();
          router.push('/login');
        } else if (error.message.includes('404')) {
          toastRef.current.error('Organization not found');
          router.push('/organizations');
        } else {
          toastRef.current.error(error.message);
        }
      }
    } finally {
      setIsLoading(false);
    }
  }, [token, orgId, router]);

  const fetchMembers = useCallback(async () => {
    if (!token || !orgId) return;
    setIsLoadingMembers(true);
    try {
      const data = await getOrganizationMembers(token, orgId);
      setMembers(data);
    } catch (error) {
      console.error('Failed to fetch members:', error);
    } finally {
      setIsLoadingMembers(false);
    }
  }, [token, orgId]);

  const fetchInviteLinks = useCallback(async () => {
    if (!token || !orgId) return;
    setIsLoadingInvites(true);
    try {
      const data = await getInviteLinks(token, orgId);
      setInviteLinks(data);
    } catch (error) {
      console.error('Failed to fetch invite links:', error);
    } finally {
      setIsLoadingInvites(false);
    }
  }, [token, orgId]);

  useEffect(() => {
    const loadData = async () => {
      if (hasCheckedAuth && isAuthenticated && token && !hasFetchedRef.current) {
        hasFetchedRef.current = true;
        try {
          await Promise.all([fetchOrganization(), fetchMembers(), fetchInviteLinks()]);
        } catch {
          hasFetchedRef.current = false;
        }
      }
    };
    loadData();
  }, [hasCheckedAuth, isAuthenticated, token, fetchOrganization, fetchMembers, fetchInviteLinks]);

  // Set initial tab from URL parameter
  useEffect(() => {
    const tab = searchParams.get('tab') as SettingsTab | null;
    if (tab && ['general', 'members', 'invites', 'danger'].includes(tab)) {
      setActiveTab(tab);
    }
  }, [searchParams]);

  // Action handlers
  const handleSaveSettings = async () => {
    if (!token || !orgId || !isAdmin || !orgName.trim() || !orgSlug.trim()) return;
    
    const originalName = organization?.name || '';
    const originalSlug = organization?.slug || '';
    const originalEmail = organization?.billing_email || '';
    
    setIsSaving(true);
    
    try {
      const data = await updateOrganization(token, orgId, {
        name: orgName.trim(),
        slug: orgSlug.trim(),
        billing_email: billingEmail.trim() || null
      });
      setOrganization(data);
      setOrgName(data.name);
      setOrgSlug(data.slug);
      setBillingEmail(data.billing_email || '');
      toast.success('Settings saved successfully');
    } catch (error) {
      setOrgName(originalName);
      setOrgSlug(originalSlug);
      setBillingEmail(originalEmail);
      const message = error instanceof Error ? error.message : 'Failed to save settings';
      toast.error(message);
    } finally {
      setIsSaving(false);
    }
  };

  const handleInviteMember = async () => {
    if (!token || !orgId || !isAdmin || !newInviteEmail.trim()) return;
    setIsCreatingInvite(true);
    try {
      await inviteMember(token, orgId, {
        email: newInviteEmail.trim(),
        role: newInviteRole
      });
      toast.success(`Invitation sent to ${newInviteEmail}`);
      setNewInviteEmail('');
      fetchMembers();
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to send invitation';
      toast.error(message);
    } finally {
      setIsCreatingInvite(false);
    }
  };

  const handleGenerateInviteLink = async () => {
    if (!token || !orgId || !isAdmin) return;
    setIsCreatingInvite(true);
    try {
      await createInviteLink(token, orgId, {
        role: newInviteRole,
        max_uses: 10,
        expires_in_days: 7
      });
      toast.success('Invite link created');
      fetchInviteLinks();
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to create invite link';
      toast.error(message);
    } finally {
      setIsCreatingInvite(false);
    }
  };

  const handleCopyInviteLink = async (code: string) => {
    await navigator.clipboard.writeText(`${window.location.origin}/join/${code}`);
    setCopiedInvite(code);
    setTimeout(() => setCopiedInvite(null), 2000);
    toast.success('Invite link copied!');
  };

  const handleDeleteInviteLink = async (inviteId: string) => {
    if (!token || !orgId) return;
    try {
      await deleteInviteLink(token, orgId, inviteId);
      toast.success('Invite link deleted');
      fetchInviteLinks();
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to delete invite link';
      toast.error(message);
    }
  };

  const handleUpdateMemberRole = async (memberId: string, newRole: 'admin' | 'member') => {
    if (!token || !orgId || !isOwner) return;
    try {
      await updateMemberRole(token, orgId, memberId, { role: newRole });
      toast.success('Member role updated');
      fetchMembers();
      setMemberDropdown(null);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to update role';
      toast.error(message);
    }
  };

  const handleRemoveMember = async (memberId: string, userId: string) => {
    if (!token || !orgId || !isAdmin || userId === organization?.owner_id) return;
    try {
      await removeMember(token, orgId, memberId);
      toast.success('Member removed');
      fetchMembers();
      setMemberDropdown(null);
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to remove member';
      toast.error(message);
    }
  };

  const handleTransferOwnership = async () => {
    if (!token || !orgId || !isOwner || !transferToUserId) return;
    setIsTransferring(true);
    try {
      await transferOwnership(token, orgId, { new_owner_id: transferToUserId });
      toast.success('Ownership transferred successfully');
      setShowTransferModal(false);
      setTransferToUserId('');
      fetchOrganization();
      fetchMembers();
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to transfer ownership';
      toast.error(message);
    } finally {
      setIsTransferring(false);
    }
  };

  const handleDeleteOrganization = async () => {
    if (!token || !orgId || !isOwner || deleteConfirmText !== organization?.name) return;
    setIsDeleting(true);
    try {
      await deleteOrganization(token, orgId);
      toast.success('Organization deleted');
      router.push('/organizations');
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to delete organization';
      toast.error(message);
    } finally {
      setIsDeleting(false);
    }
  };

  const hasChanges = Boolean(
    organization &&
    (orgName !== organization.name || 
     orgSlug !== organization.slug || 
     billingEmail !== (organization.billing_email || ''))
  );

  if (!hasCheckedAuth || isLoading) {
    return null;
  }

  if (!isAuthenticated || !token || !organization) return null;

  if (!isAdmin) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-8 max-w-md text-center">
          <Shield className="w-16 h-16 text-red-400 mx-auto mb-4" />
          <h2 className="text-2xl font-bold text-white mb-2">Access Denied</h2>
          <p className="text-white/60 mb-6">You don't have permission to access organization settings.</p>
          <Link href="/organizations" className="inline-flex items-center gap-2 px-6 py-3 bg-purple-500 text-white rounded-lg hover:bg-purple-600 transition-colors">
            <ArrowLeft className="w-4 h-4" />
            Back to Organizations
          </Link>
        </div>
      </div>
    );
  }

  const tabs = [
    { id: 'general' as const, label: 'General', icon: <Settings className="w-4 h-4" /> },
    { id: 'members' as const, label: 'Members', icon: <Users className="w-4 h-4" /> },
    { id: 'invites' as const, label: 'Invitations', icon: <UserPlus className="w-4 h-4" /> },
    { id: 'danger' as const, label: 'Danger Zone', icon: <AlertTriangle className="w-4 h-4" /> }
  ];

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen">
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center gap-4">
            <Link href="/organizations" className="p-2 hover:bg-white/10 rounded-lg transition-colors">
              <ArrowLeft className="w-5 h-5 text-white" />
            </Link>
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                <Settings className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-white">Organization Settings</h1>
                <p className="text-sm text-purple-300">{organization.name}</p>
              </div>
            </div>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-8">
        <div className="flex flex-col lg:flex-row gap-8">
          <div className="lg:w-64 flex-shrink-0">
            <nav className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl overflow-hidden">
              {tabs.map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`w-full flex items-center gap-3 px-4 py-3 text-left transition-colors ${
                    activeTab === tab.id
                      ? 'bg-purple-500/20 text-purple-300 border-l-2 border-purple-500'
                      : 'text-white/70 hover:bg-white/5 hover:text-white'
                  } ${tab.id === 'danger' ? 'text-red-400 hover:text-red-300' : ''}`}
                >
                  {tab.icon}
                  <span className="font-medium">{tab.label}</span>
                </button>
              ))}
            </nav>

            <div className="mt-6 backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-4">
              <div className="flex items-center gap-3 mb-4">
                <div className="w-12 h-12 bg-gradient-to-br from-purple-500 to-pink-500 rounded-xl flex items-center justify-center text-white font-bold text-lg">
                  {organization.name.charAt(0).toUpperCase()}
                </div>
                <div>
                  <h3 className="text-white font-semibold">{organization.name}</h3>
                  <p className="text-white/50 text-sm">@{organization.slug}</p>
                </div>
              </div>
              <div className="space-y-2 text-sm">
                <div className="flex items-center gap-2 text-white/50">
                  <Users className="w-4 h-4" />
                  <span>{members.length} member{members.length !== 1 ? 's' : ''}</span>
                </div>
                <div className="flex items-center gap-2 text-white/50">
                  <Calendar className="w-4 h-4" />
                  <span>Created {new Date(organization.created_at).toLocaleDateString()}</span>
                </div>
              </div>
            </div>
          </div>

          <div className="flex-1 min-w-0">
            {activeTab === 'general' && (
              <GeneralSettings
                organization={organization}
                orgName={orgName}
                setOrgName={setOrgName}
                orgSlug={orgSlug}
                setOrgSlug={setOrgSlug}
                billingEmail={billingEmail}
                setBillingEmail={setBillingEmail}
                hasChanges={hasChanges}
                isSaving={isSaving}
                onSave={handleSaveSettings}
                onCopyId={() => {
                  navigator.clipboard.writeText(organization.id);
                  toast.success('Organization ID copied');
                }}
              />
            )}

            {activeTab === 'members' && (
              <MembersTab
                members={members}
                organization={organization}
                currentUserId={user?.id || ''}
                isOwner={isOwner}
                isLoadingMembers={isLoadingMembers}
                memberDropdown={memberDropdown}
                setMemberDropdown={setMemberDropdown}
                onRefresh={fetchMembers}
                onUpdateRole={handleUpdateMemberRole}
                onRemoveMember={handleRemoveMember}
              />
            )}

            {activeTab === 'invites' && (
              <InvitesTab
                newInviteEmail={newInviteEmail}
                setNewInviteEmail={setNewInviteEmail}
                newInviteRole={newInviteRole}
                setNewInviteRole={setNewInviteRole}
                isCreatingInvite={isCreatingInvite}
                inviteLinks={inviteLinks}
                isLoadingInvites={isLoadingInvites}
                copiedInvite={copiedInvite}
                onInviteByEmail={handleInviteMember}
                onGenerateLink={handleGenerateInviteLink}
                onCopyLink={handleCopyInviteLink}
                onDeleteLink={handleDeleteInviteLink}
              />
            )}

            {activeTab === 'danger' && (
              <DangerZoneTab
                isOwner={isOwner}
                organizationName={organization.name}
                showDeleteConfirm={showDeleteConfirm}
                setShowDeleteConfirm={setShowDeleteConfirm}
                deleteConfirmText={deleteConfirmText}
                setDeleteConfirmText={setDeleteConfirmText}
                isDeleting={isDeleting}
                onTransferOwnership={() => setShowTransferModal(true)}
                onDeleteOrganization={handleDeleteOrganization}
              />
            )}
          </div>
        </div>
      </main>

      <TransferOwnershipModal
        isOpen={showTransferModal}
        onClose={() => {
          setShowTransferModal(false);
          setTransferToUserId('');
        }}
        members={members}
        currentUserId={user?.id || ''}
        transferToUserId={transferToUserId}
        setTransferToUserId={setTransferToUserId}
        isTransferring={isTransferring}
        onTransfer={handleTransferOwnership}
      />
    </div>
  );
}

// Main export with Suspense
export default function OrganizationSettingsPage() {
  return (
    <Suspense fallback={
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    }>
      <OrganizationSettingsContent />
    </Suspense>
  );
}