'use client';

import { useRef, useState, useEffect } from 'react';
import { Upload, FolderOpen } from 'lucide-react';

interface FileUploadButtonProps {
  onFilesSelected: (files: File[]) => void;
  accept?: string;
  multiple?: boolean;
  isFolder?: boolean;
}

export default function FileUploadButton({
  onFilesSelected,
  accept = '.py,.js,.ts,.java,.cpp,.go,.c,.cs,.rb,.php,.swift,.kt,.rs',
  multiple = true,
  isFolder = false,
}: FileUploadButtonProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  // Set webkitdirectory attribute when isFolder changes
  useEffect(() => {
    if (fileInputRef.current) {
      if (isFolder) {
        fileInputRef.current.setAttribute('webkitdirectory', '');
        fileInputRef.current.setAttribute('directory', '');
      } else {
        fileInputRef.current.removeAttribute('webkitdirectory');
        fileInputRef.current.removeAttribute('directory');
      }
    }
  }, [isFolder]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    if (files.length > 0) {
      onFilesSelected(files);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);

    const files = Array.from(e.dataTransfer.files);
    if (files.length > 0) {
      onFilesSelected(files);
    }
  };

  const handleClick = () => {
    fileInputRef.current?.click();
  };

  return (
    <div className="w-full">
      <input
        ref={fileInputRef}
        type="file"
        accept={isFolder ? undefined : accept}
        multiple={multiple}
        onChange={handleFileChange}
        className="hidden"
      />

      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={handleClick}
        className={`
          border-2 border-dashed rounded-lg p-8 text-center cursor-pointer
          transition-all duration-300 backdrop-blur-md
          ${isDragging 
            ? 'border-purple-500 bg-purple-500/10 scale-105' 
            : 'border-white/20 bg-white/5 hover:border-white/40 hover:bg-white/10'
          }
        `}
      >
        <div className="flex flex-col items-center gap-3">
          {isFolder ? (
            <FolderOpen className="w-12 h-12 text-purple-400" />
          ) : (
            <Upload className="w-12 h-12 text-purple-400" />
          )}
          
          <div>
            <p className="text-lg font-medium text-white">
              {isFolder ? 'Upload Folder' : 'Upload Files'}
            </p>
            <p className="text-sm text-white/60 mt-1">
              Drag and drop or click to browse
            </p>
          </div>

          <div className="text-xs text-white/40 mt-2">
            Supported: .py, .js, .ts, .java, .cpp, .go, .c, .cs, .rb, .php, .swift, .kt, .rs
            <br />
            Max size: 1MB per file
          </div>
        </div>
      </div>
    </div>
  );
}
