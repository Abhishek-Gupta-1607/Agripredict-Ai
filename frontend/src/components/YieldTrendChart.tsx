import React from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export const YieldTrendChart: React.FC<{
  trend: Array<{ year: number; yield_t_ha: number }>;
  predictedYield?: number;
  regionalAvg?: number | null;
}> = ({ trend, predictedYield, regionalAvg }) => {
  if (!trend || trend.length === 0) {
    return (
      <p className="text-sm text-slate-500">
        No district-specific historical series available for this crop-season combination.
      </p>
    );
  }

  const chartData = [
    ...trend.map((t) => ({ year: String(t.year), yield: t.yield_t_ha })),
    ...(predictedYield !== undefined ? [{ year: 'Forecast', yield: predictedYield }] : []),
  ];

  return (
    <div className="h-64 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="year" tick={{ fontSize: 12 }} />
          <YAxis tick={{ fontSize: 12 }} unit=" t/ha" />
          <Tooltip formatter={(val: number) => [`${val.toFixed(2)} t/ha`, 'Yield']} />
          {regionalAvg ? (
            <ReferenceLine
              y={regionalAvg}
              stroke="#0284c7"
              strokeDasharray="4 4"
              label={{ value: `Avg ${regionalAvg.toFixed(2)}`, fill: '#0284c7', fontSize: 11 }}
            />
          ) : null}
          <Line
            type="monotone"
            dataKey="yield"
            stroke="#16a34a"
            strokeWidth={2.5}
            dot={{ r: 4, fill: '#15803d' }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
};
