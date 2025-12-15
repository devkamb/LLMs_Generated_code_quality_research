import { Building2, Save, Loader2, Mail, Copy } from 'lucide-react';
import { Organization } from '@/lib/api';

interface GeneralSettingsProps {
  organization: Organization;
  orgName: string;
  setOrgName: (name: string) => void;
  orgSlug: string;
  setOrgSlug: (slug: string) => void;
  billingEmail: string;
  setBillingEmail: (email: string) => void;
  hasChanges: boolean;
  isSaving: boolean;
  onSave: () => void;
  onCopyId: () => void;
}

export default function GeneralSettings({
  organization,
  orgName,
  setOrgName,
  orgSlug,
  setOrgSlug,
  billingEmail,
  setBillingEmail,
  hasChanges,
  isSaving,
  onSave,
  onCopyId
}: GeneralSettingsProps) {
  return (
    <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-6">
      <h2 className="text-xl font-bold text-white mb-6 flex items-center gap-2">
        <Building2 className="w-5 h-5" />
        General Settings
      </h2>

      <div className="space-y-6">
        {/* Organization Name */}
        <div>
          <label className="text-white text-sm mb-2 block font-medium">
            Organization Name <span className="text-red-400">*</span>
          </label>
          <input
            type="text"
            value={orgName}
            onChange={(e) => setOrgName(e.target.value)}
            className="w-full bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
            placeholder="Acme Inc"
          />
        </div>

        {/* Slug */}
        <div>
          <label className="text-white text-sm mb-2 block font-medium">
            Organization Slug <span className="text-red-400">*</span>
          </label>
          <div className="flex items-center gap-2">
            <span className="text-white/40 text-sm">migrately.com/org/</span>
            <input
              type="text"
              value={orgSlug}
              onChange={(e) =>
                setOrgSlug(e.target.value.toLowerCase().replace(/[^a-z0-9-]/g, ''))
              }
              className="flex-1 bg-white/5 border border-white/20 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
              placeholder="acme-inc"
            />
          </div>
          <p className="text-white/40 text-xs mt-1">
            Only lowercase letters, numbers, and hyphens
          </p>
        </div>

        {/* Billing Email */}
        <div>
          <label className="text-white text-sm mb-2 block font-medium">
            Billing Email
          </label>
          <div className="relative">
            <Mail className="absolute left-3 top-1/2 -translate-y-1/2 w-5 h-5 text-white/40" />
            <input
              type="email"
              value={billingEmail}
              onChange={(e) => setBillingEmail(e.target.value)}
              className="w-full bg-white/5 border border-white/20 text-white rounded-lg pl-10 pr-4 py-3 focus:outline-none focus:ring-2 focus:ring-purple-500"
              placeholder="billing@example.com"
            />
          </div>
          <p className="text-white/40 text-xs mt-1">
            Used for billing notifications and invoices
          </p>
        </div>

        {/* Organization ID */}
        <div>
          <label className="text-white text-sm mb-2 block font-medium">
            Organization ID
          </label>
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={organization.id}
              readOnly
              className="flex-1 bg-white/5 border border-white/10 text-white/60 rounded-lg px-4 py-3 cursor-not-allowed"
            />
            <button
              onClick={onCopyId}
              className="p-3 bg-white/10 hover:bg-white/20 rounded-lg transition-colors"
            >
              <Copy className="w-5 h-5 text-white/60" />
            </button>
          </div>
        </div>

        {/* Save Button */}
        <div className="flex items-center justify-between pt-4 border-t border-white/10">
          <p className="text-white/50 text-sm">
            {hasChanges ? 'You have unsaved changes' : 'No changes to save'}
          </p>
          <button
            onClick={onSave}
            disabled={isSaving || !hasChanges}
            className="flex items-center gap-2 px-6 py-3 bg-gradient-to-r from-purple-500 to-pink-500 text-white rounded-lg font-semibold hover:shadow-lg transition-all disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isSaving ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Saving...
              </>
            ) : (
              <>
                <Save className="w-4 h-4" />
                Save Changes
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}