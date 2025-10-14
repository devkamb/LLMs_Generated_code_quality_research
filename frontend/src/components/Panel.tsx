
import React from 'react';

interface PanelProps {
  title: string;
  description?: string;
  children: React.ReactNode;
  as?: 'card' | 'section';
  className?: string;
}

export const Panel: React.FC<PanelProps> = ({ title, description, children, as = 'card', className = '' }) => {
  const baseClasses = 'bg-surface rounded-lg shadow-subtle';
  const sectionClasses = 'border border-surface-2';

  const containerClasses = `${as === 'card' ? baseClasses : ''} ${className}`;

  return (
    <div className={containerClasses}>
      <div className={`p-4 ${as === 'section' ? sectionClasses : ''} rounded-t-lg`}>
        <h2 className="font-semibold text-text">{title}</h2>
        {description && <p className="text-sm text-muted mt-1">{description}</p>}
      </div>
      <div className="p-4">
        {children}
      </div>
    </div>
  );
};

export default Panel;
