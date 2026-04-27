import React from 'react';

export const BentoCard = ({ children, className = '', title }) => {
  return (
    <div className={`glass glass-hover rounded-2xl p-6 flex flex-col transition-all duration-300 ${className}`}>
      {title && (
        <h3 className="text-sleep-400 font-medium text-sm tracking-wider uppercase mb-4">
          {title}
        </h3>
      )}
      <div className="flex-grow flex flex-col">
        {children}
      </div>
    </div>
  );
};
