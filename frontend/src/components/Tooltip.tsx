
import React from 'react';

interface TooltipProps {
  text: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

export const Tooltip: React.FC<TooltipProps> = ({ text, children, className = '' }) => {
  return (
    <div className={`relative flex items-center group ${className}`}>
      {children}
      <div className="absolute bottom-full mb-2 w-max bg-surface-2 text-text text-sm rounded-md p-2 opacity-0 group-hover:opacity-100 transition-opacity duration-220 pointer-events-none">
        {text}
      </div>
    </div>
  );
};

export default Tooltip;
