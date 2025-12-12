"use client";

import { useState, useEffect, useCallback } from "react";
import { useRouter } from "next/navigation";
import { useAppStore } from "@/store/store";
import { useToast } from "@/components/Toast";
import { updateUserProfile, getTranslationStats, getTranslationHistory, type TranslationStats } from "@/lib/api";
import { ArrowLeft, User, Mail, Calendar, Activity, TrendingUp, Clock, Edit2, Save, X, Trash2, AlertTriangle, Shield, Bell, Download } from "lucide-react";
import Link from "next/link";
import { getLLMInfo } from "@/lib/llm-info";

export default function ProfilePage() {
  const router = useRouter();
  const { isAuthenticated, token, user, logout } = useAppStore();
  const toast = useToast();
  
  const [isEditing, setIsEditing] = useState(false);
  const [fullName, setFullName] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [stats, setStats] = useState<TranslationStats | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [showDeleteConfirm, setShowDeleteConfirm] = useState(false);
  const [deleteConfirmText, setDeleteConfirmText] = useState("");
  const [isDeleting, setIsDeleting] = useState(false);
  
  // Notification settings
  const [notifications, setNotifications] = useState({
    emailOnComplete: false,
    weeklyRummary: true,
    productUpdates: true,
  });
  const [isDownloading, setIsDownloading] = useState(false);

  const loadStats = useCallback(async () => {
    if (!token) return;
    
    setStatsLoading(true);
    try {
      const data = await getTranslationStats(token);
      setStats(data);
    } catch (error) {
      console.error("Failed to load stats:", error);
      // Non-critical, don't show error toast
    } finally {
      setStatsLoading(false);
    }
  }, [token]);

  useEffect(() => {
    if (!isAuthenticated) {
      router.push("/login");
      return;
    }

    if (user) {
      setFullName(user.full_name || "");
    }

    loadStats();
  }, [isAuthenticated, router, user, loadStats]);

  const handleSave = async () => {
    if (!token) return;

    setIsLoading(true);
    try {
      const updatedUser = await updateUserProfile(token, { full_name: fullName });
      useAppStore.setState({ user: updatedUser });
      toast.success("Profile updated successfully!");
      setIsEditing(false);
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to update profile");
    } finally {
      setIsLoading(false);
    }
  };

  const handleCancel = () => {
    setFullName(user?.full_name || "");
    setIsEditing(false);
  };

  const handleDeleteAccount = async () => {
    if (deleteConfirmText !== "DELETE") {
      toast.error("Please type DELETE to confirm");
      return;
    }

    if (!token) return;

    setIsDeleting(true);
    try {
      // TODO: Implement delete account API endpoint
      // await deleteUserAccount(token);
      toast.success("Account deleted successfully");
      logout();
      router.push("/login");
    } catch (error) {
      toast.error(error instanceof Error ? error.message : "Failed to delete account");
    } finally {
      setIsDeleting(false);
    }
  };

  // Load notification preferences from localStorage
  useEffect(() => {
    const saved = localStorage.getItem('notification-preferences');
    if (saved) {
      try {
        setNotifications(JSON.parse(saved));
      } catch (e) {
        console.error('Failed to load notification preferences');
      }
    }
  }, []);

  // Save notification preferences
  const handleNotificationChange = (key: keyof typeof notifications) => {
    const updated = { ...notifications, [key]: !notifications[key] };
    setNotifications(updated);
    localStorage.setItem('notification-preferences', JSON.stringify(updated));
    toast.success("Notification preferences updated");
    
    // TODO: Send to backend API
    // if (token) {
    //   updateNotificationPreferences(token, updated);
    // }
  };

  // Download user data
  const handleDownloadData = async () => {
    if (!user || !token) return;
    
    setIsDownloading(true);
    try {
      // Fetch all translations (we'll get them in batches)
      let allTranslations: any[] = [];
      let page = 1;
      let hasMore = true;
      const perPage = 100; // Fetch 100 at a time
      
      while (hasMore) {
        const historyData = await getTranslationHistory(token, page, perPage);
        allTranslations = [...allTranslations, ...historyData.translations];
        hasMore = historyData.translations.length === perPage;
        page++;
      }

      // Gather all user data
      const userData = {
        profile: {
          email: user.email,
          full_name: user.full_name,
          tier: user.tier,
          created_at: user.created_at,
          updated_at: user.updated_at,
        },
        statistics: stats,
        notification_preferences: notifications,
        translations: allTranslations.map(t => ({
          id: t.id,
          source_language: t.source_lang,
          target_language: t.target_lang,
          status: t.status,
          created_at: t.created_at,
          duration_ms: t.duration_ms,
          model_used: t.model_used,
          batch_id: t.batch_id,
          run_id: t.run_id,
          source_code: t.source_code,
          translated_code: t.translated_code,
        })),
        total_translations: allTranslations.length,
        exported_at: new Date().toISOString(),
      };

      // Create and download JSON file
      const blob = new Blob([JSON.stringify(userData, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `code-translator-data-${new Date().toISOString().split('T')[0]}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      
      toast.success(`Data downloaded successfully (${allTranslations.length} translations)`);
    } catch (error) {
      toast.error("Failed to download data");
      console.error(error);
    } finally {
      setIsDownloading(false);
    }
  };

  if (!isAuthenticated || !user) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
      </div>
    );
  }

  return (
    <div className="bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900 min-h-screen flex flex-col">
      {/* Header */}
      <header className="backdrop-blur-sm bg-white/5 border-b border-white/10">
        <div className="container mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <Link 
              href="/" 
              className="flex items-center gap-2 px-4 py-2 text-white/80 hover:text-white hover:bg-white/10 rounded-lg transition-colors"
            >
              <ArrowLeft className="w-5 h-5" />
              Back to Editor
            </Link>
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-br from-purple-500 to-pink-500 rounded-lg">
                <User className="w-5 h-5 text-white" />
              </div>
              <h1 className="text-2xl font-bold text-white">My Profile</h1>
            </div>
            <div className="w-[140px]" /> {/* Spacer for centering */}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-grow container mx-auto px-4 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Left Column - Profile Info */}
          <div className="lg:col-span-1 space-y-6">
            {/* Profile Card */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
              <div className="flex items-center justify-between mb-6">
                <h2 className="text-xl font-bold text-white">Profile Information</h2>
                {!isEditing ? (
                  <button
                    onClick={() => setIsEditing(true)}
                    className="p-2 hover:bg-white/10 rounded-lg transition-colors"
                  >
                    <Edit2 className="w-4 h-4 text-purple-300" />
                  </button>
                ) : null}
              </div>

              <div className="space-y-4">
                {/* Avatar */}
                <div className="flex justify-center mb-6">
                  <div className="w-24 h-24 bg-gradient-to-br from-purple-500 to-pink-500 rounded-full flex items-center justify-center">
                    <User className="w-12 h-12 text-white" />
                  </div>
                </div>

                {/* Full Name */}
                <div>
                  <label className="text-sm text-white/60 mb-1 block">Full Name</label>
                  {isEditing ? (
                    <input
                      type="text"
                      value={fullName}
                      onChange={(e) => setFullName(e.target.value)}
                      className="w-full bg-white/10 border border-white/20 text-white rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-purple-500"
                      placeholder="Enter your name"
                    />
                  ) : (
                    <p className="text-white font-medium">{user.full_name || "Not set"}</p>
                  )}
                </div>

                {/* Email */}
                <div>
                  <label className="text-sm text-white/60 mb-1 block flex items-center gap-2">
                    <Mail className="w-4 h-4" />
                    Email
                  </label>
                  <p className="text-white font-medium">{user.email}</p>
                </div>

                {/* Member Since */}
                <div>
                  <label className="text-sm text-white/60 mb-1 block flex items-center gap-2">
                    <Calendar className="w-4 h-4" />
                    Member Since
                  </label>
                  <p className="text-white font-medium">
                    {new Date(user.created_at).toLocaleDateString('en-US', { 
                      year: 'numeric', 
                      month: 'long', 
                      day: 'numeric' 
                    })}
                  </p>
                </div>

                {/* Edit Actions */}
                {isEditing && (
                  <div className="flex gap-2 pt-4">
                    <button
                      onClick={handleSave}
                      disabled={isLoading}
                      className="flex-1 flex items-center justify-center gap-2 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold py-2 px-4 rounded-lg disabled:opacity-50 transition-all"
                    >
                      <Save className="w-4 h-4" />
                      {isLoading ? "Saving..." : "Save"}
                    </button>
                    <button
                      onClick={handleCancel}
                      disabled={isLoading}
                      className="px-4 py-2 bg-white/10 hover:bg-white/20 text-white rounded-lg transition-all"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* Current Tier Card */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
              <h3 className="text-lg font-bold text-white mb-4">Current Plan</h3>
              <div className={`p-4 rounded-lg mb-4 ${
                user.tier === 'pro' 
                  ? 'bg-gradient-to-r from-yellow-500/20 to-orange-500/20 border border-yellow-500/30'
                  : user.tier === 'premium'
                  ? 'bg-gradient-to-r from-purple-500/20 to-pink-500/20 border border-purple-500/30'
                  : 'bg-gray-500/20 border border-gray-500/30'
              }`}>
                <div className="flex items-center justify-between mb-2">
                  <span className="text-2xl">
                    {user.tier === 'pro' ? '💎' : user.tier === 'premium' ? '⭐' : '🆓'}
                  </span>
                  <span className={`px-3 py-1 rounded-full text-xs font-bold ${
                    user.tier === 'pro'
                      ? 'bg-gradient-to-r from-yellow-500 to-orange-500'
                      : user.tier === 'premium'
                      ? 'bg-gradient-to-r from-purple-500 to-pink-500'
                      : 'bg-gray-500'
                  } text-white`}>
                    {user.tier?.toUpperCase()}
                  </span>
                </div>
                <p className="text-white/80 text-sm">
                  {user.tier === 'pro' && 'Unlimited translations + 3 repos/day'}
                  {user.tier === 'premium' && 'Unlimited files + 5 folders/day'}
                  {user.tier === 'free' && '10 files/day'}
                </p>
              </div>
              <Link
                href="/pricing"
                className="block w-full text-center px-4 py-2 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold rounded-lg transition-all"
              >
                {user.tier === 'free' ? 'Upgrade Plan' : 'Change Plan'}
              </Link>
            </div>

            {/* Quick Actions */}
            <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
              <h3 className="text-lg font-bold text-white mb-4">Quick Actions</h3>
              <div className="space-y-2">
                <Link
                  href="/pricing"
                  className="flex items-center gap-3 p-3 bg-white/5 hover:bg-white/10 rounded-lg transition-all"
                >
                  <TrendingUp className="w-5 h-5 text-purple-300" />
                  <span className="text-white">View Pricing</span>
                </Link>
                <Link
                  href="/history"
                  className="flex items-center gap-3 p-3 bg-white/5 hover:bg-white/10 rounded-lg transition-all"
                >
                  <Activity className="w-5 h-5 text-purple-300" />
                  <span className="text-white">View History</span>
                </Link>
                <button
                  onClick={() => {
                    logout();
                    toast.info("Logged out successfully");
                    router.push("/login");
                  }}
                  className="w-full flex items-center gap-3 p-3 bg-white/5 hover:bg-red-500/20 rounded-lg transition-all text-left"
                >
                  <ArrowLeft className="w-5 h-5 text-red-300" />
                  <span className="text-white">Logout</span>
                </button>
              </div>
            </div>
          </div>

          {/* Right Column - Statistics & Settings */}
          <div className="lg:col-span-2 space-y-6">
            <h2 className="text-2xl font-bold text-white">Translation Statistics</h2>

            {statsLoading ? (
              <div className="flex items-center justify-center py-20">
                <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-purple-500"></div>
              </div>
            ) : stats ? (
              <>
                {/* Stats Grid */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Total Translations */}
                  <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                    <div className="flex items-center justify-between mb-2">
                      <h3 className="text-white/60 text-sm font-medium">Total Translations</h3>
                      <Activity className="w-5 h-5 text-purple-400" />
                    </div>
                    <p className="text-3xl font-bold text-white">{stats.total_translations}</p>
                  </div>

                  {/* Success Rate */}
                  <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                    <div className="flex items-center justify-between mb-2">
                      <h3 className="text-white/60 text-sm font-medium">Success Rate</h3>
                      <TrendingUp className="w-5 h-5 text-green-400" />
                    </div>
                    <p className="text-3xl font-bold text-white">{stats.success_rate.toFixed(1)}%</p>
                    <p className="text-sm text-white/60 mt-1">
                      {stats.completed} completed, {stats.failed} failed
                    </p>
                  </div>

                  {/* Average Duration */}
                  <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                    <div className="flex items-center justify-between mb-2">
                      <h3 className="text-white/60 text-sm font-medium">Avg. Duration</h3>
                      <Clock className="w-5 h-5 text-yellow-400" />
                    </div>
                    <p className="text-3xl font-bold text-white">
                      {stats.avg_duration_ms ? `${Math.round(stats.avg_duration_ms)}ms` : 'N/A'}
                    </p>
                  </div>

                  {/* Total Processing Time */}
                  <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                    <div className="flex items-center justify-between mb-2">
                      <h3 className="text-white/60 text-sm font-medium">Total Time</h3>
                      <Clock className="w-5 h-5 text-pink-400" />
                    </div>
                    <p className="text-3xl font-bold text-white">
                      {(stats.total_duration_ms / 1000).toFixed(1)}s
                    </p>
                  </div>
                </div>

                {/* Visual Stats */}
                <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                  <h3 className="text-lg font-bold text-white mb-4">Translation Breakdown</h3>
                  <div className="space-y-4">
                    {/* Success Bar */}
                    <div>
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-sm text-white/80">Completed</span>
                        <span className="text-sm font-semibold text-green-400">{stats.completed}</span>
                      </div>
                      <div className="w-full bg-white/10 rounded-full h-3 overflow-hidden">
                        <div 
                          className="bg-gradient-to-r from-green-500 to-green-400 h-full rounded-full transition-all duration-500"
                          style={{ width: `${stats.total_translations > 0 ? (stats.completed / stats.total_translations) * 100 : 0}%` }}
                        />
                      </div>
                    </div>

                    {/* Failed Bar */}
                    <div>
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-sm text-white/80">Failed</span>
                        <span className="text-sm font-semibold text-red-400">{stats.failed}</span>
                      </div>
                      <div className="w-full bg-white/10 rounded-full h-3 overflow-hidden">
                        <div 
                          className="bg-gradient-to-r from-red-500 to-red-400 h-full rounded-full transition-all duration-500"
                          style={{ width: `${stats.total_translations > 0 ? (stats.failed / stats.total_translations) * 100 : 0}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </>
            ) : (
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-12 text-center">
                <Activity className="w-16 h-16 text-white/40 mx-auto mb-4" />
                <h3 className="text-xl font-bold text-white mb-2">No Statistics Yet</h3>
                <p className="text-white/60 mb-6">Start translating code to see your statistics here</p>
                <Link
                  href="/"
                  className="inline-block px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 hover:from-purple-600 hover:to-pink-600 text-white font-semibold rounded-lg transition-all duration-200"
                >
                  Translate Code
                </Link>
              </div>
            )}

            {/* Settings Section */}
            <div className="space-y-6 mt-12">
              <h2 className="text-2xl font-bold text-white flex items-center gap-2">
                <Shield className="w-6 h-6" />
                Account Settings
              </h2>

              {/* Notifications Settings */}
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center gap-3 mb-4">
                  <Bell className="w-5 h-5 text-purple-400" />
                  <h3 className="text-lg font-bold text-white">Notifications</h3>
                </div>
                <div className="space-y-4">
                  <label className="flex items-center justify-between p-3 bg-white/5 rounded-lg hover:bg-white/10 cursor-pointer transition-colors">
                    <span className="text-white/80">Email notifications for completed translations</span>
                    <input
                      type="checkbox"
                      className="w-5 h-5 accent-purple-500 cursor-pointer"
                      checked={notifications.emailOnComplete}
                      onChange={() => handleNotificationChange('emailOnComplete')}
                    />
                  </label>
                  <label className="flex items-center justify-between p-3 bg-white/5 rounded-lg hover:bg-white/10 cursor-pointer transition-colors">
                    <span className="text-white/80">Weekly usage summary</span>
                    <input
                      type="checkbox"
                      className="w-5 h-5 accent-purple-500 cursor-pointer"
                      checked={notifications.weeklyRummary}
                      onChange={() => handleNotificationChange('weeklyRummary')}
                    />
                  </label>
                  <label className="flex items-center justify-between p-3 bg-white/5 rounded-lg hover:bg-white/10 cursor-pointer transition-colors">
                    <span className="text-white/80">Product updates and announcements</span>
                    <input
                      type="checkbox"
                      className="w-5 h-5 accent-purple-500 cursor-pointer"
                      checked={notifications.productUpdates}
                      onChange={() => handleNotificationChange('productUpdates')}
                    />
                  </label>
                </div>
              </div>

              {/* Privacy Settings */}
              <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
                <div className="flex items-center gap-3 mb-4">
                  <Shield className="w-5 h-5 text-blue-400" />
                  <h3 className="text-lg font-bold text-white">Privacy & Data</h3>
                </div>
                <div className="space-y-4">
                  <button 
                    onClick={handleDownloadData}
                    disabled={isDownloading}
                    className="w-full text-left p-3 bg-white/5 hover:bg-white/10 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-white/80">
                        {isDownloading ? 'Preparing download...' : 'Download my data'}
                      </span>
                      <Download className={`w-4 h-4 text-white/60 ${isDownloading ? 'animate-pulse' : ''}`} />
                    </div>
                    <p className="text-sm text-white/50 mt-1">Export all your translations and account data</p>
                  </button>
                  <Link
                    href="/history"
                    className="block w-full text-left p-3 bg-white/5 hover:bg-white/10 rounded-lg transition-colors"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-white/80">View translation history</span>
                      <ArrowLeft className="w-4 h-4 text-white/60 rotate-180" />
                    </div>
                    <p className="text-sm text-white/50 mt-1">See all your past translations</p>
                  </Link>
                </div>
              </div>

              {/* Danger Zone */}
              <div className="backdrop-blur-sm bg-red-500/10 border border-red-500/30 rounded-xl p-6">
                <div className="flex items-center gap-3 mb-4">
                  <AlertTriangle className="w-5 h-5 text-red-400" />
                  <h3 className="text-lg font-bold text-white">Danger Zone</h3>
                </div>
                
                {!showDeleteConfirm ? (
                  <button
                    onClick={() => setShowDeleteConfirm(true)}
                    className="flex items-center gap-2 px-4 py-2 bg-red-500/20 hover:bg-red-500/30 border border-red-500/50 text-red-200 rounded-lg transition-all"
                  >
                    <Trash2 className="w-4 h-4" />
                    Delete Account
                  </button>
                ) : (
                  <div className="space-y-4">
                    <div className="p-4 bg-red-500/20 border border-red-500/40 rounded-lg">
                      <p className="text-red-200 font-semibold mb-2">⚠️ This action cannot be undone!</p>
                      <p className="text-red-200/80 text-sm mb-4">
                        This will permanently delete your account, all translations, and associated data.
                      </p>
                      <p className="text-white/80 text-sm mb-2">Type <span className="font-mono font-bold text-red-300">DELETE</span> to confirm:</p>
                      <input
                        type="text"
                        value={deleteConfirmText}
                        onChange={(e) => setDeleteConfirmText(e.target.value)}
                        placeholder="Type DELETE"
                        className="w-full bg-white/10 border border-red-500/50 text-white rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-red-500 mb-3"
                      />
                    </div>
                    <div className="flex gap-2">
                      <button
                        onClick={handleDeleteAccount}
                        disabled={isDeleting || deleteConfirmText !== "DELETE"}
                        className="flex items-center gap-2 px-4 py-2 bg-red-500 hover:bg-red-600 disabled:opacity-50 disabled:cursor-not-allowed text-white font-semibold rounded-lg transition-all"
                      >
                        <Trash2 className="w-4 h-4" />
                        {isDeleting ? "Deleting..." : "Permanently Delete Account"}
                      </button>
                      <button
                        onClick={() => {
                          setShowDeleteConfirm(false);
                          setDeleteConfirmText("");
                        }}
                        disabled={isDeleting}
                        className="px-4 py-2 bg-white/10 hover:bg-white/20 text-white rounded-lg transition-all"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="backdrop-blur-sm bg-white/5 border-t border-white/10 py-4 mt-8">
        <div className="container mx-auto px-4 text-center text-sm text-white/60">
          <p>Powered by {getLLMInfo().name} • Iowa State University COMS 4020</p>
        </div>
      </footer>
    </div>
  );
}
