import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, ScatterChart, Scatter
} from 'recharts';

function MetricsChart({ demo, protocolName }) {
  const protocol = demo.protocols[protocolName];
  const paperValues = protocol.paper.values;
  const replicatedValues = protocol.replicated.values;

  // Prepare data for comparison chart
  const comparisonData = Object.keys(paperValues).map(modelName => {
    const paperMetrics = paperValues[modelName];
    const replicatedMetrics = replicatedValues[modelName] || {};

    return {
      model: modelName.length > 15 ? modelName.substring(0, 15) + '...' : modelName,
      fullModel: modelName,
      paper: paperMetrics.accuracy || 0,
      agent: replicatedMetrics.accuracy || 0
    };
  });

  // Prepare data for correlation scatter plot
  const scatterData = Object.keys(paperValues).map(modelName => {
    const paperMetrics = paperValues[modelName];
    const replicatedMetrics = replicatedValues[modelName] || {};

    return {
      paper: paperMetrics.accuracy || 0,
      agent: replicatedMetrics.accuracy || 0,
      model: modelName
    };
  });

  const tooltipStyle = {
    background: 'var(--bg-secondary)',
    padding: '12px',
    border: '1px solid rgba(255,255,255,0.1)',
    borderRadius: '8px',
    color: 'var(--text-primary)'
  };

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      return (
        <div style={tooltipStyle}>
          <p style={{ fontWeight: '600', marginBottom: '4px' }}>{data.fullModel || data.model}</p>
          {payload.map((entry, index) => (
            <p key={index} style={{ color: entry.color, fontSize: '14px', margin: '2px 0' }}>
              {entry.name}: {entry.value.toFixed(1)}%
            </p>
          ))}
        </div>
      );
    }
    return null;
  };

  return (
    <div>
      {/* Comparison Bar Chart */}
      <div className="card" style={{ marginBottom: '24px', padding: '24px' }}>
        <h4 style={{ marginBottom: '16px', fontSize: '15px', fontWeight: '600' }}>Paper vs Agent</h4>
        <ResponsiveContainer width="100%" height={350}>
          <BarChart data={comparisonData} margin={{ top: 20, right: 20, left: 0, bottom: 60 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
            <XAxis
              dataKey="model"
              angle={-45}
              textAnchor="end"
              height={100}
              interval={0}
              tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
              axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
            />
            <YAxis
              domain={[0, 100]}
              tick={{ fill: 'var(--text-tertiary)', fontSize: 12 }}
              axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
            />
            <Tooltip content={<CustomTooltip />} />
            <Legend wrapperStyle={{ color: 'var(--text-secondary)' }} />
            <Bar dataKey="paper" fill="#0a84ff" name="Paper" radius={[3, 3, 0, 0]} />
            <Bar dataKey="agent" fill="#30d158" name="Agent" radius={[3, 3, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Correlation Scatter Plot */}
      <div className="card" style={{ padding: '24px' }}>
        <h4 style={{ marginBottom: '16px', fontSize: '15px', fontWeight: '600' }}>Correlation</h4>
        <ResponsiveContainer width="100%" height={350}>
          <ScatterChart margin={{ top: 20, right: 20, left: 0, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.08)" />
            <XAxis
              type="number"
              dataKey="paper"
              name="Paper"
              domain={[0, 100]}
              tick={{ fill: 'var(--text-tertiary)', fontSize: 12 }}
              axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
            />
            <YAxis
              type="number"
              dataKey="agent"
              name="Agent"
              domain={[0, 100]}
              tick={{ fill: 'var(--text-tertiary)', fontSize: 12 }}
              axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
            />
            <Tooltip
              cursor={{ strokeDasharray: '3 3' }}
              content={({ active, payload }) => {
                if (active && payload && payload.length) {
                  const data = payload[0].payload;
                  return (
                    <div style={tooltipStyle}>
                      <p style={{ fontWeight: '600', marginBottom: '4px' }}>{data.model}</p>
                      <p style={{ fontSize: '14px', margin: '2px 0' }}>Paper: {data.paper.toFixed(1)}%</p>
                      <p style={{ fontSize: '14px', margin: '2px 0' }}>Agent: {data.agent.toFixed(1)}%</p>
                      <p style={{ fontSize: '14px', margin: '2px 0', color: 'var(--text-tertiary)' }}>
                        Δ {(data.agent - data.paper).toFixed(1)}%
                      </p>
                    </div>
                  );
                }
                return null;
              }}
            />
            <Scatter data={scatterData} fill="#bf5af2" />
            {/* Perfect correlation line */}
            <Scatter
              data={[{ paper: 0, agent: 0 }, { paper: 100, agent: 100 }]}
              fill="none"
              stroke="rgba(255,255,255,0.2)"
              strokeWidth={1}
              strokeDasharray="4 4"
              line
            />
          </ScatterChart>
        </ResponsiveContainer>
        <p style={{ textAlign: 'center', color: 'var(--text-tertiary)', marginTop: '12px', fontSize: '12px' }}>
          Dotted line = perfect correlation
        </p>
      </div>
    </div>
  );
}

export default MetricsChart;

