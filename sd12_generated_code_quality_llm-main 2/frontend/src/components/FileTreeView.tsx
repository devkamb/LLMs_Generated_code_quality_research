'use client';

import { useState } from 'react';
import { File, Folder, ChevronRight, ChevronDown } from 'lucide-react';

export interface FileNode {
  name: string;
  path: string;
  size: number;
  type: string;
  selected: boolean;
  isDirectory: boolean;
  file?: File;
  children?: FileNode[];
}

interface FileTreeViewProps {
  files: FileNode[];
  onSelectionChange: (path: string, selected: boolean) => void;
  onSelectAll: () => void;
  onDeselectAll: () => void;
  onClearAll: () => void;
}

export default function FileTreeView({
  files,
  onSelectionChange,
  onSelectAll,
  onDeselectAll,
  onClearAll,
}: FileTreeViewProps) {
  const [expandedFolders, setExpandedFolders] = useState<Set<string>>(new Set());

  // Auto-expand root folders when files change
  useState(() => {
    if (files.length > 0) {
      const rootFolders = files.filter(f => f.isDirectory).map(f => f.path);
      setExpandedFolders(new Set(rootFolders));
    }
  });

  const toggleFolder = (path: string) => {
    setExpandedFolders(prev => {
      const next = new Set(prev);
      if (next.has(path)) {
        next.delete(path);
      } else {
        next.add(path);
      }
      return next;
    });
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const getTotalSelected = (): number => {
    const countSelected = (nodes: FileNode[]): number => {
      return nodes.reduce((count, node) => {
        if (!node.isDirectory && node.selected) return count + 1;
        if (node.children) return count + countSelected(node.children);
        return count;
      }, 0);
    };
    return countSelected(files);
  };

  const getTotalSize = (): number => {
    const sumSize = (nodes: FileNode[]): number => {
      return nodes.reduce((sum, node) => {
        if (!node.isDirectory && node.selected) return sum + node.size;
        if (node.children) return sum + sumSize(node.children);
        return sum;
      }, 0);
    };
    return sumSize(files);
  };

  const renderNode = (node: FileNode, depth: number = 0) => {
    const isExpanded = expandedFolders.has(node.path);
    const paddingLeft = depth * 20 + 8;

    if (node.isDirectory) {
      return (
        <div key={node.path}>
          <div
            className="flex items-center gap-2 py-2 px-2 hover:bg-white/5 rounded cursor-pointer"
            style={{ paddingLeft: `${paddingLeft}px` }}
            onClick={() => toggleFolder(node.path)}
          >
            {isExpanded ? (
              <ChevronDown className="w-4 h-4 text-purple-400" />
            ) : (
              <ChevronRight className="w-4 h-4 text-purple-400" />
            )}
            <Folder className="w-4 h-4 text-yellow-400" />
            <span className="text-sm text-white">{node.name}</span>
            {node.children && (
              <span className="text-xs text-white/40 ml-auto">
                ({node.children.length} items)
              </span>
            )}
          </div>
          {isExpanded && node.children && (
            <div>
              {node.children.map(child => renderNode(child, depth + 1))}
            </div>
          )}
        </div>
      );
    }

    return (
      <div
        key={node.path}
        className="flex items-center gap-2 py-2 px-2 hover:bg-white/5 rounded"
        style={{ paddingLeft: `${paddingLeft}px` }}
      >
        <input
          type="checkbox"
          checked={node.selected}
          onChange={(e) => onSelectionChange(node.path, e.target.checked)}
          className="w-4 h-4 rounded border-white/20 bg-white/10 text-purple-500 focus:ring-purple-500"
        />
        <File className="w-4 h-4 text-purple-400" />
        <span className="text-sm text-white flex-1">{node.name}</span>
        <span className="text-xs text-white/40">{formatFileSize(node.size)}</span>
      </div>
    );
  };

  if (files.length === 0) {
    return null;
  }

  return (
    <div className="w-full backdrop-blur-md bg-white/5 rounded-lg border border-white/10 p-4">
      <div className="flex items-center justify-between mb-4 pb-3 border-b border-white/10">
        <div>
          <h3 className="text-lg font-medium text-white">Uploaded Files</h3>
          <p className="text-sm text-white/60">
            {getTotalSelected()} files selected • {formatFileSize(getTotalSize())} total
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={onSelectAll}
            className="px-3 py-1 text-sm bg-purple-500/20 hover:bg-purple-500/30 text-purple-400 rounded transition-colors"
          >
            Select All
          </button>
          <button
            onClick={onDeselectAll}
            className="px-3 py-1 text-sm bg-white/10 hover:bg-white/20 text-white rounded transition-colors"
          >
            Deselect All
          </button>
          <button
            onClick={onClearAll}
            className="px-3 py-1 text-sm bg-red-500/20 hover:bg-red-500/30 text-red-400 rounded transition-colors"
          >
            Clear All
          </button>
        </div>
      </div>

      <div className="max-h-96 overflow-y-auto">
        {files.map(node => renderNode(node))}
      </div>
    </div>
  );
}
