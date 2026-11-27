import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ShapContribution } from '../types/api';

export const ShapChart: React.FC<{ contributions: ShapContribution[] }> = ({
  contributions,
}) => {
  const data = contributions.slice(0, 8).map((c) => ({
    name: c.label.length > 26 ? `${c.label.slice(0, 24)}…` : c.label,
    shap: c.shap_value,
    explanation: c.explanation,
  }));

  if (data.length === 0) return null;

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 8, right: 24, left: 40, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis type="number" tick={{ fontSize: 12 }} />
          <YAxis type="category" dataKey="name" width={175} tick={{ fontSize: 11 }} />
          <Tooltip formatter={(v: number) => [`${v >= 0 ? '+' : ''}${v.toFixed(3)} t/ha`, 'SHAP Impact']} />
          <Bar dataKey="shap" radius={[0, 4, 4, 0]}>
            {data.map((entry, idx) => (
              <Cell key={idx} fill={entry.shap >= 0 ? '#16a34a' : '#dc2626'} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
};
