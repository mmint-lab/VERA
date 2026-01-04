import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

function ThreeWayComparison({ data }) {
  const chartData = [
    {
      source: 'Paper',
      accuracy: data.original_paper_accuracy,
      year: data.original_paper_year,
      fill: '#0a84ff'
    },
    {
      source: 'Thesis',
      accuracy: data.human_thesis_accuracy,
      year: data.human_thesis_year,
      fill: '#ffd60a'
    },
    {
      source: 'Agent',
      accuracy: data.agent_accuracy,
      year: data.agent_year,
      fill: '#30d158'
    }
  ];

  return (
    <div>
      {/* Stats Row */}
      <div style={{ display: 'flex', gap: '48px', marginBottom: '48px', flexWrap: 'wrap' }}>
        <div>
          <div style={{ fontSize: '11px', color: 'var(--text-tertiary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>
            Paper ({data.original_paper_year})
          </div>
          <div style={{ fontSize: '28px', fontWeight: '600', color: '#0a84ff' }}>
            {data.original_paper_accuracy.toFixed(1)}%
          </div>
        </div>
        <div>
          <div style={{ fontSize: '11px', color: 'var(--text-tertiary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>
            Thesis ({data.human_thesis_year})
          </div>
          <div style={{ fontSize: '28px', fontWeight: '600', color: '#ffd60a' }}>
            {data.human_thesis_accuracy.toFixed(1)}%
          </div>
        </div>
        <div>
          <div style={{ fontSize: '11px', color: 'var(--text-tertiary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>
            Agent ({data.agent_year})
          </div>
          <div style={{ fontSize: '28px', fontWeight: '600', color: '#30d158' }}>
            {data.agent_accuracy.toFixed(2)}%
          </div>
        </div>
      </div>

      {/* Chart */}
      <div className="card" style={{ marginBottom: '24px', padding: '24px' }}>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={chartData} margin={{ top: 20, right: 20, left: 0, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
            <XAxis 
              dataKey="source" 
              tick={{ fill: 'var(--text-secondary)', fontSize: 13 }}
              axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
            />
            <YAxis
              domain={[60, 85]}
              tick={{ fill: 'var(--text-tertiary)', fontSize: 12 }}
              axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
            />
            <Tooltip
              contentStyle={{
                background: 'var(--bg-secondary)',
                border: '1px solid rgba(255,255,255,0.1)',
                borderRadius: '8px',
                color: 'var(--text-primary)'
              }}
              formatter={(value) => [`${value.toFixed(1)}%`, 'Accuracy']}
            />
            <Bar dataKey="accuracy" radius={[4, 4, 0, 0]}>
              {chartData.map((entry, index) => (
                <Cell key={`cell-${index}`} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Findings */}
      <div className="card">
        <h3 style={{ fontSize: '15px', fontWeight: '600', marginBottom: '16px' }}>Summary</h3>
        <div style={{ fontSize: '14px', color: 'var(--text-secondary)', lineHeight: '1.8' }}>
          <p style={{ marginBottom: '12px' }}>
            <strong style={{ color: 'var(--text-primary)' }}>Agent vs Thesis:</strong>{' '}
            <span style={{ color: data.agent_vs_thesis_delta > 0 ? 'var(--success-color)' : 'var(--danger-color)', fontWeight: '500' }}>
              {data.agent_vs_thesis_delta > 0 ? '+' : ''}{data.agent_vs_thesis_delta.toFixed(2)}%
            </span>
          </p>
          <p style={{ marginBottom: '12px' }}>
            <strong style={{ color: 'var(--text-primary)' }}>Agent vs Paper:</strong>{' '}
            <span style={{ color: Math.abs(data.agent_vs_paper_delta) < 3 ? 'var(--success-color)' : 'var(--warning-color)', fontWeight: '500' }}>
              {data.agent_vs_paper_delta > 0 ? '+' : ''}{data.agent_vs_paper_delta.toFixed(2)}%
            </span>
          </p>
          <p style={{ color: 'var(--text-tertiary)', fontSize: '13px' }}>
            The autonomous agent achieved better results than the human-replicated thesis study.
          </p>
        </div>
      </div>
    </div>
  );
}

export default ThreeWayComparison;

