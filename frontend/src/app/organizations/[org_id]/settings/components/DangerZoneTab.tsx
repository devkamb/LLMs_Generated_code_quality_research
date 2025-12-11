import { Crown, AlertTriangle, Trash2, Loader2 } from 'lucide-react';

interface DangerZoneTabProps {
  isOwner: boolean;
  organizationName: string;
  showDeleteConfirm: boolean;
  setShowDeleteConfirm: (show: boolean) => void;
  deleteConfirmText: string;
  setDeleteConfirmText: (text: string) => void;
  isDeleting: boolean;
  onTransferOwnership: () => void;
  onDeleteOrganization: () => void;
}

export default function DangerZoneTab({
  isOwner,
  organizationName,
  showDeleteConfirm,
  setShowDeleteConfirm,
  deleteConfirmText,
  setDeleteConfirmText,
  isDeleting,
  onTransferOwnership,
  onDeleteOrganization
}: DangerZoneTabProps) {
  if (!isOwner) {
    return (
      <div className="backdrop-blur-sm bg-white/5 border border-white/10 rounded-xl p-8 text-center">
        <AlertTriangle className="w-16 h-16 text-white/40 mx-auto mb-4" />
        <h2 className="text-xl font-bold text-white mb-2">Owner Access Required</h2>
        <p className="text-white/60">
          Only the organization owner can access danger zone settings.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Transfer Ownership */}
      <div className="backdrop-blur-sm bg-yellow-500/10 border border-yellow-500/30 rounded-xl p-6">
        <div className="flex items-center gap-3 mb-4">
          <Crown className="w-5 h-5 text-yellow-400" />
          <h2 className="text-xl font-bold text-white">Transfer Ownership</h2>
        </div>
        <p className="text-white/70 mb-4">
          Transfer this organization to another member. You will become an admin after the transfer.
        </p>
        <button
          onClick={onTransferOwnership}
          className="flex items-center gap-2 px-4 py-2 bg-yellow-500/20 hover:bg-yellow-500/30 border border-yellow-500/30 text-yellow-300 rounded-lg transition-colors"
        >
          <Crown className="w-4 h-4" />
          Transfer Ownership
        </button>
      </div>

      {/* Delete Organization */}
      <div className="backdrop-blur-sm bg-red-500/10 border border-red-500/30 rounded-xl p-6">
        <div className="flex items-center gap-3 mb-4">
          <AlertTriangle className="w-5 h-5 text-red-400" />
          <h2 className="text-xl font-bold text-white">Delete Organization</h2>
        </div>
        <p className="text-white/70 mb-4">
          Permanently delete this organization and all its data. This action cannot be undone.
        </p>

        {!showDeleteConfirm ? (
          <button
            onClick={() => setShowDeleteConfirm(true)}
            className="flex items-center gap-2 px-4 py-2 bg-red-500/20 hover:bg-red-500/30 border border-red-500/30 text-red-400 rounded-lg transition-colors"
          >
            <Trash2 className="w-4 h-4" />
            Delete Organization
          </button>
        ) : (
          <div className="space-y-4 p-4 bg-red-500/10 border border-red-500/30 rounded-lg">
            <p className="text-red-300 text-sm">
              Type <strong>{organizationName}</strong> to confirm deletion:
            </p>
            <input
              type="text"
              value={deleteConfirmText}
              onChange={(e) => setDeleteConfirmText(e.target.value)}
              placeholder={organizationName}
              className="w-full bg-white/5 border border-red-500/30 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-red-500"
            />
            <div className="flex gap-3">
              <button
                onClick={onDeleteOrganization}
                disabled={isDeleting || deleteConfirmText !== organizationName}
                className="flex items-center gap-2 px-4 py-2 bg-red-500 hover:bg-red-600 text-white rounded-lg font-semibold transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
              >
                {isDeleting ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Deleting...
                  </>
                ) : (
                  <>
                    <Trash2 className="w-4 h-4" />
                    Delete Forever
                  </>
                )}
              </button>
              <button
                onClick={() => {
                  setShowDeleteConfirm(false);
                  setDeleteConfirmText('');
                }}
                className="px-4 py-2 bg-white/10 hover:bg-white/20 text-white rounded-lg transition-colors"
              >
                Cancel
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}