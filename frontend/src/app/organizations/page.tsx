'use client';

import { useState, useEffect, useCallback } from 'react';
import { useRouter } from 'next/navigation';
import { useAppStore } from '@/store/store';
import { useToast } from '@/components/Toast';
import {
  Users,
  Plus,
  Settings,
  FolderOpen,
  Trash2,
  Crown,
  Calendar,
  Mail,
  Search,
  Building2,
  ArrowLeft,
  MoreVertical,
  UserPlus,
  LogOut
} from 'lucide-react';
import Link from 'next/link';

interface Organization {
  id: string;
  name: string;
  slug: string;
  owner_id: string;
  billing_email: string;
  created_at: string;
  updated_at: string;
}

interface OrganizationMember {
  id: string;
  user_id: string;
  organization_id: string;
  role: string;
  invited_at: string;
  accepted_at: string | null;
}

export default function OrganizationsPage() {
  const router = useRouter();
  const { isAuthenticated, token, user, logout } = useAppStore();
  const toast = useToast();
  const [organizations, setOrganizations] = useState<Organization[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [showDeleteModal, setShowDeleteModal] = useState<string | null>(null);
  const [newOrgName, setNewOrgName] = useState('');
  const [newOrgSlug, setNewOrgSlug] = useState('');
  const [newOrgBillingEmail, setNewOrgBillingEmail] = useState('');
  const [hasCheckedAuth, setHasCheckedAuth] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [isCreating, setIsCreating] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [activeDropdown, setActiveDropdown] = useState<string | null>(null);

  // Check authentication - wait for store to hydrate
  useEffect(() => {
    const timer = setTimeout(() => {
      setHasCheckedAuth(true);
      if (!isAuthenticated || !token) {
        router.push('/login');
      }
    }, 100);

    return () => clearTimeout(timer);
  }, [isAuthenticated, token, router]);

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      const target = e.target as HTMLElement;
      if (target.closest('[data-dropdown-menu]')) {
        return;
      }
      if (target.closest('[data-dropdown-trigger]')) {
        return;
      }
      setActiveDropdown(null);
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const fetchOrganizations = useCallback(async () => {
    if (!token) {
      setIsLoading(false);
      return;
    }

    setIsLoading(true);
    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/organizations/`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (response.ok) {
        const data = await response.json();
        setOrganizations(data);
      } else if (response.status === 401) {
        // Token is invalid/expired - logout and redirect
        console.error('Token expired or invalid');
        logout();
        router.push('/login');
        return;
      } else {
        console.error('Failed to fetch organizations:', response.status);
      }
    } catch (error) {
      console.error('Failed to fetch organizations:', error);
    } finally {
      setIsLoading(false);
    }
  }, [token, logout, router]);

  // Only fetch when we've confirmed auth and have a token
  useEffect(() => {
    if (hasCheckedAuth && isAuthenticated && token) {
      fetchOrganizations();
    }
  }, [hasCheckedAuth, isAuthenticated, token, fetchOrganizations]);

  const handleCreateOrg = async () => {
    if (!token) return;

    if (user?.tier === 'free') {
      toast.error('Organizations require at least a Premium subscription');
      router.push('/pricing');
      return;
    }

    if (!newOrgName.trim()) {
      toast.error('Organization name is required');
      return;
    }

    if (!newOrgSlug.trim()) {
      toast.error('Organization slug is required');
      return;
    }

    setIsCreating(true);
    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/organizations/`, {
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${token}`,
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          name: newOrgName.trim(),
          slug: newOrgSlug.trim(),
          billing_email: newOrgBillingEmail.trim() || user?.email
        })
      });

      if (response.ok) {
        toast.success('Organization created successfully!');
        setShowCreateModal(false);
        setNewOrgName('');
        setNewOrgSlug('');
        setNewOrgBillingEmail('');
        fetchOrganizations();
      } else if (response.status === 401) {
        logout();
        router.push('/login');
      } else {
        const error = await response.json();
        toast.error(error.detail || 'Failed to create organization');
      }
    } catch (error) {
      toast.error('Failed to create organization');
    } finally {
      setIsCreating(false);
    }
  };

  const handleDeleteOrg = async (orgId: string) => {
    if (!token) return;

    setIsDeleting(true);
    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/organizations/${orgId}`, {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (response.ok || response.status === 204) {
        toast.success('Organization deleted successfully');
        setShowDeleteModal(null);
        fetchOrganizations();
      } else if (response.status === 401) {
        logout();
        router.push('/login');
      } else {
        const error = await response.json();
        toast.error(error.detail || 'Failed to delete organization');
      }
    } catch (error) {
      toast.error('Failed to delete organization');
    } finally {
      setIsDeleting(false);
    }
  };


  const handleLeaveOrg = async (orgId: string) => {
    if (!token || !user) return;

    try {
      // First, get members to find current user's membership ID
      const membersResponse = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/organizations/${orgId}/members`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (!membersResponse.ok) {
        toast.error('Failed to fetch membership info');
        return;
      }

      const members: OrganizationMember[] = await membersResponse.json();
      const currentMember = members.find(m => m.user_id === user.id);

      if (!currentMember) {
        toast.error('You are not a member of this organization');
        return;
      }

      // Now delete using the member ID
      const response = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/organizations/${orgId}/members/${currentMember.id}`, {
        method: 'DELETE',
        headers: { 'Authorization': `Bearer ${token}` }
      });

      if (response.ok || response.status === 204) {
        toast.success('Left organization successfully');
        fetchOrganizations();
      } else if (response.status === 401) {
        logout();
        router.push('/login');
      } else {
        const error = await response.json();
        toast.error(error.detail || 'Failed to leave organization');
      }
    } catch (error) {
      toast.error('Failed to leave organization');
    }
  };

  const canCreateOrg = user?.tier !== 'free';

  const filteredOrganizations = organizations.filter(org =>
    org.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
    org.slug.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const ownedOrgs = filteredOrganizations.filter(org => org.owner_id === user?.id);
  const memberOrgs = filteredOrganizations.filter(org => org.owner_id !== user?.id);

  // Show nothing until auth is checked
  if (!hasCheckedAuth) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    );
  }

  // Redirect handled by useEffect, show nothing while redirecting
  if (!isAuthenticated || !token) {
    return null;
  }

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <Link
                href="/"
                className="p-2 hover:bg-white/10 rounded-lg transition-colors"
              >
                <ArrowLeft className="w-5 h-5 text-white" />
              </Link>
              <div className="flex items-center gap-3">
                <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                  <Building2 className="w-6 h-6 text-white" />
                </div>
                <div>
                  <h1 className="text-2xl font-bold text-white">Organizations</h1>
                  <p className="text-sm text-purple-300">Manage your teams and projects</p>
                </div>
              </div>
            </div>
            <div className="flex items-center gap-3">
              {/* Tier Badge */}
              <div className={`px-3 py-1 rounded-full text-xs font-bold ${user?.tier === 'pro'
                  ? 'bg-gradient-to-r from-yellow-500 to-orange-500 text-white'
                  : user?.tier === 'premium'
                    ? 'bg-gradient-to-r from-purple-500 to-pink-500 text-white'
                    : 'bg-gray-600 text-gray-200'
                }`}>
                {user?.tier === 'pro' ? '💎 PRO' : user?.tier === 'premium' ? '⭐ PREMIUM' : '🆓 FREE'}
              </div>
            </div>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-8">
        {/* Action Bar */}
        <div className="flex flex-col sm:flex-row gap-4 mb-8">
          {/* Search */}
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 w-5 h-5 text-white/40" />
            <input
              type="text"
              placeholder="Search organizations..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-10 pr-4 py-3 bg-white/5 border border-white/10 text-white placeholder:text-white/40 rounded-lg focus:outline-none focus:ring-2 focus:ring-purple-500"
            />
          </div>

          {/* Create Button */}
          <button
            onClick={() => canCreateOrg ? setShowCreateModal(true) : router.push('/pricing')}
            className={`px-6 py-3 rounded-lg font-semibold flex items-center justify-center gap-2 transition-all ${canCreateOrg
                ? 'bg-gradient-to-r from-purple-500 to-pink-500 text-white hover:shadow-lg hover:shadow-purple-500/25'
                : 'bg-gray-500/50 text-gray-300 cursor-not-allowed'
              }`}
          >
            <Plus className="w-5 h-5" />
            {canCreateOrg ? 'Create Organization' : '🔒 Premium Required'}
          </button>
        </div>

        {/* Stats Overview */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-8">
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-4">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-purple-500/20 rounded-lg">
                <Building2 className="w-5 h-5 text-purple-400" />
              </div>
              <div>
                <p className="text-white/60 text-sm">Total Organizations</p>
                <p className="text-2xl font-bold text-white">{organizations.length}</p>
              </div>
            </div>
          </div>
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-4">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-yellow-500/20 rounded-lg">
                <Crown className="w-5 h-5 text-yellow-400" />
              </div>
              <div>
                <p className="text-white/60 text-sm">Owned by You</p>
                <p className="text-2xl font-bold text-white">{ownedOrgs.length}</p>
              </div>
            </div>
          </div>
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-4">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-blue-500/20 rounded-lg">
                <Users className="w-5 h-5 text-blue-400" />
              </div>
              <div>
                <p className="text-white/60 text-sm">Member Of</p>
                <p className="text-2xl font-bold text-white">{memberOrgs.length}</p>
              </div>
            </div>
          </div>
        </div>

        {/* Organizations List */}
        {isLoading ? (
          <div className="flex items-center justify-center py-20">
            <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
          </div>
        ) : filteredOrganizations.length === 0 ? (
          <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-12 text-center">
            <Building2 className="w-16 h-16 text-white/40 mx-auto mb-4" />
            <h3 className="text-xl font-bold text-white mb-2">
              {searchQuery ? 'No Organizations Found' : 'No Organizations Yet'}
            </h3>
            <p className="text-white/60 mb-6">
              {searchQuery
                ? 'Try adjusting your search query'
                : 'Create your first organization to start collaborating with your team'
              }
            </p>
            {!searchQuery && canCreateOrg && (
              <button
                onClick={() => setShowCreateModal(true)}
                className="px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg font-semibold hover:shadow-lg transition-all"
              >
                <Plus className="w-5 h-5 inline mr-2" />
                Create Organization
              </button>
            )}
          </div>
        ) : (
          <div className="space-y-6">
            {/* Owned Organizations */}
            {ownedOrgs.length > 0 && (
              <div>
                <h2 className="text-lg font-semibold text-white mb-4 flex items-center gap-2">
                  <Crown className="w-5 h-5 text-yellow-400" />
                  Your Organizations
                </h2>
                <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
                  {ownedOrgs.map((org) => (
                    <OrganizationCard
                      key={org.id}
                      org={org}
                      isOwner={true}
                      activeDropdown={activeDropdown}
                      setActiveDropdown={setActiveDropdown}
                      onDelete={() => setShowDeleteModal(org.id)}
                      onLeave={() => { }}
                    />
                  ))}
                </div>
              </div>
            )}

            {/* Member Organizations */}
            {memberOrgs.length > 0 && (
              <div>
                <h2 className="text-lg font-semibold text-white mb-4 flex items-center gap-2">
                  <Users className="w-5 h-5 text-blue-400" />
                  Member Organizations
                </h2>
                <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
                  {memberOrgs.map((org) => (
                    <OrganizationCard
                      key={org.id}
                      org={org}
                      isOwner={false}
                      activeDropdown={activeDropdown}
                      setActiveDropdown={setActiveDropdown}
                      onDelete={() => { }}
                      onLeave={() => handleLeaveOrg(org.id)}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Create Modal */}
        {showCreateModal && (
          <div className="fixed inset-0 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4 z-50">
            <div className="bg-slate-900 border border-white/10 rounded-xl p-8 max-w-md w-full shadow-2xl">
              <div className="flex items-center gap-3 mb-6">
                <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                  <Building2 className="w-6 h-6 text-white" />
                </div>
                <h2 className="text-2xl font-bold text-white">Create Organization</h2>
              </div>

              <div className="space-y-4">
                <div>
                  <label className="text-white text-sm mb-2 block font-medium">
                    Organization Name <span className="text-red-400">*</span>
                  </label>
                  <input
                    type="text"
                    value={newOrgName}
                    onChange={(e) => {
                      setNewOrgName(e.target.value);
                      setNewOrgSlug(e.target.value.toLowerCase().replace(/\s+/g, '-').replace(/[^a-z0-9-]/g, ''));
                    }}
                    className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
                    placeholder="Acme Inc"
                  />
                </div>

                <div>
                  <label className="text-white text-sm mb-2 block font-medium">
                    Slug (URL) <span className="text-red-400">*</span>
                  </label>
                  <div className="flex items-center">
                    <span className="text-white/40 text-sm mr-2">migrately.com/org/</span>
                    <input
                      type="text"
                      value={newOrgSlug}
                      onChange={(e) => setNewOrgSlug(e.target.value.toLowerCase().replace(/[^a-z0-9-]/g, ''))}
                      className="flex-1 bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
                      placeholder="acme-inc"
                    />
                  </div>
                  <p className="text-white/40 text-xs mt-1">Only lowercase letters, numbers, and hyphens</p>
                </div>

                <div>
                  <label className="text-white text-sm mb-2 block font-medium">
                    Billing Email <span className="text-white/40">(optional)</span>
                  </label>
                  <input
                    type="email"
                    value={newOrgBillingEmail}
                    onChange={(e) => setNewOrgBillingEmail(e.target.value)}
                    className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
                    placeholder={user?.email || 'billing@example.com'}
                  />
                  <p className="text-white/40 text-xs mt-1">Defaults to your email if not specified</p>
                </div>

                <div className="flex gap-3 mt-6">
                  <button
                    onClick={handleCreateOrg}
                    disabled={isCreating || !newOrgName.trim() || !newOrgSlug.trim()}
                    className="flex-1 bg-gradient-to-r from-purple-500 to-pink-500 text-white px-6 py-3 rounded-lg font-semibold hover:shadow-lg transition-all disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
                  >
                    {isCreating ? (
                      <>
                        <div className="animate-spin rounded-full h-4 w-4 border-t-2 border-b-2 border-white"></div>
                        Creating...
                      </>
                    ) : (
                      <>
                        <Plus className="w-5 h-5" />
                        Create
                      </>
                    )}
                  </button>
                  <button
                    onClick={() => {
                      setShowCreateModal(false);
                      setNewOrgName('');
                      setNewOrgSlug('');
                      setNewOrgBillingEmail('');
                    }}
                    className="flex-1 bg-white/10 text-white px-6 py-3 rounded-lg hover:bg-white/20 transition-colors"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Delete Confirmation Modal */}
        {showDeleteModal && (
          <div className="fixed inset-0 bg-black/50 backdrop-blur-sm flex items-center justify-center p-4 z-50">
            <div className="bg-slate-900 border border-red-500/30 rounded-xl p-8 max-w-md w-full shadow-2xl">
              <div className="flex items-center gap-3 mb-4">
                <div className="p-2 bg-red-500/20 rounded-lg">
                  <Trash2 className="w-6 h-6 text-red-400" />
                </div>
                <h2 className="text-2xl font-bold text-white">Delete Org</h2>
              </div>

              <p className="text-white/70 mb-6">
                Are you sure you want to delete this organization? This action cannot be undone and will permanently delete all projects and data associated with it.
              </p>

              <div className="flex gap-3">
                <button
                  onClick={() => handleDeleteOrg(showDeleteModal)}
                  disabled={isDeleting}
                  className="flex-1 bg-red-500 text-white px-6 py-3 rounded-lg font-semibold hover:bg-red-600 transition-all disabled:opacity-50 flex items-center justify-center gap-2"
                >
                  {isDeleting ? (
                    <>
                      <div className="animate-spin rounded-full h-4 w-4 border-t-2 border-b-2 border-white"></div>
                      Deleting...
                    </>
                  ) : (
                    <>
                      <Trash2 className="w-5 h-5" />
                      Delete
                    </>
                  )}
                </button>
                <button
                  onClick={() => setShowDeleteModal(null)}
                  className="flex-1 bg-white/10 text-white px-6 py-3 rounded-lg hover:bg-white/20 transition-colors"
                >
                  Cancel
                </button>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

// Organization Card Component
interface OrganizationCardProps {
  org: Organization;
  isOwner: boolean;
  activeDropdown: string | null;
  setActiveDropdown: (id: string | null) => void;
  onDelete: () => void;
  onLeave: () => void;
}

function OrganizationCard({
  org,
  isOwner,
  activeDropdown,
  setActiveDropdown,
  onDelete,
  onLeave
}: OrganizationCardProps) {
  const handleToggleDropdown = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setActiveDropdown(activeDropdown === org.id ? null : org.id);
  };

  return (
    <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6 hover:bg-white/10 transition-all group">
      {/* Header */}
      <div className="flex items-start justify-between mb-4">
        <div className="flex items-center gap-3">
          <div className="w-12 h-12 bg-gradient-to-br from-purple-500 to-pink-500 rounded-xl flex items-center justify-center text-white font-bold text-lg">
            {org.name.charAt(0).toUpperCase()}
          </div>
          <div>
            <h3 className="text-lg font-bold text-white">{org.name}</h3>
            <p className="text-white/60 text-sm">@{org.slug}</p>
          </div>
        </div>

        {/* Dropdown Menu */}
        <div className="relative">
          <button
            data-dropdown-trigger
            onClick={handleToggleDropdown}
            className="p-2 hover:bg-white/10 rounded-lg transition-colors"
          >
            <MoreVertical className="w-5 h-5 text-white/60 hover:text-white" />
          </button>

          {activeDropdown === org.id && (
            <div
              data-dropdown-menu
              className="absolute right-0 top-full mt-1 w-48 bg-slate-800 border border-white/10 rounded-lg shadow-xl z-50 overflow-hidden"
            >
              <Link
                href={`/organizations/${org.id}/settings`}
                className="flex items-center gap-2 px-4 py-3 text-white/80 hover:bg-white/10 transition-colors"
                onClick={() => setActiveDropdown(null)}
              >
                <Settings className="w-4 h-4" />
                Settings
              </Link>
              {isOwner ? (
                <button
                  onClick={() => {
                    onDelete();
                    setActiveDropdown(null);
                  }}
                  className="w-full flex items-center gap-2 px-4 py-3 text-red-400 hover:bg-red-500/10 transition-colors"
                >
                  <Trash2 className="w-4 h-4" />
                  Delete Org
                </button>
              ) : (
                <button
                  onClick={() => {
                    onLeave();
                    setActiveDropdown(null);
                  }}
                  className="w-full flex items-center gap-2 px-4 py-3 text-yellow-400 hover:bg-yellow-500/10 transition-colors"
                >
                  <LogOut className="w-4 h-4" />
                  Leave Org
                </button>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Info */}
      <div className="space-y-2 mb-4">
        <div className="flex items-center gap-2 text-white/50 text-sm">
          <Mail className="w-4 h-4" />
          <span className="truncate">{org.billing_email || 'No billing email'}</span>
        </div>
        <div className="flex items-center gap-2 text-white/50 text-sm">
          <Calendar className="w-4 h-4" />
          <span>Created {new Date(org.created_at).toLocaleDateString()}</span>
        </div>
      </div>

      {/* Role Badge */}
      <div className="mb-4">
        {isOwner ? (
          <span className="inline-flex items-center gap-1 px-2 py-1 bg-yellow-500/20 text-yellow-300 text-xs rounded-full">
            <Crown className="w-3 h-3" />
            Owner
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 px-2 py-1 bg-blue-500/20 text-blue-300 text-xs rounded-full">
            <Users className="w-3 h-3" />
            Member
          </span>
        )}
      </div>

      {/* Actions */}
      <div className="flex gap-2">
        <Link
          href={`/organizations/${org.id}/projects`}
          className="flex-1 px-4 py-2 bg-purple-500/20 text-purple-300 rounded-lg hover:bg-purple-500/30 flex items-center justify-center gap-2 text-sm font-medium transition-colors"
        >
          <FolderOpen className="w-4 h-4" />
          Projects
        </Link>
        {isOwner && (
          <Link
            href={`/organizations/${org.id}/members`}
            className="px-4 py-2 bg-white/10 text-white rounded-lg hover:bg-white/20 flex items-center justify-center gap-2 transition-colors"
          >
            <UserPlus className="w-4 h-4" />
          </Link>
        )}
      </div>
    </div>
  );
}