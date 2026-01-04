import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import axios from 'axios';
import DemoCard from '../components/DemoCard';

function Home() {
  const [demos, setDemos] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchDemos();
  }, []);

  const fetchDemos = async () => {
    try {
      const response = await axios.get('http://localhost:8000/api/demos');
      setDemos(response.data);
      setLoading(false);
    } catch (err) {
      console.error('Error fetching demos:', err);
      setError(err.message);
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="loading">
        <div className="spinner"></div>
        <p style={{ marginTop: '16px' }}>Loading demos...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="container">
        <div className="card" style={{ textAlign: 'center', color: 'var(--danger-color)' }}>
          <h2>⚠️ Error Loading Demos</h2>
          <p>{error}</p>
          <p style={{ marginTop: '16px', color: 'var(--text-secondary)' }}>
            Make sure the backend is running: <code>python run_web.py</code>
          </p>
        </div>
      </div>
    );
  }

  // Calculate overall stats
  const totalModels = demos.reduce((sum, demo) => sum + demo.models_count, 0);
  const avgRM = demos.reduce((sum, demo) => sum + demo.rm_score, 0) / demos.length;
  const threeWayDemos = demos.filter(d => d.demo_type === 'three_way').length;

  return (
    <div className="container">
      {/* Header */}
      <div style={{ maxWidth: '680px', marginBottom: '64px' }}>
        <h1 style={{ 
          fontSize: '48px', 
          fontWeight: '600', 
          marginBottom: '16px',
          letterSpacing: '-0.025em',
          lineHeight: '1.1'
        }}>
          Replication Agent
        </h1>
        <p style={{ 
          fontSize: '17px', 
          color: 'var(--text-secondary)', 
          lineHeight: '1.6'
        }}>
          Automatically extract and replicate machine learning benchmarks from research papers. 
          Compare agent results against paper-reported metrics.
        </p>
      </div>

      {/* Stats Row */}
      <div style={{
        display: 'flex',
        gap: '48px',
        marginBottom: '64px',
        flexWrap: 'wrap'
      }}>
        <div>
          <div style={{ fontSize: '32px', fontWeight: '600', marginBottom: '4px' }}>
            {demos.length}
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
            Papers
          </div>
        </div>
        <div>
          <div style={{ fontSize: '32px', fontWeight: '600', marginBottom: '4px' }}>
            {totalModels}
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
            Models
          </div>
        </div>
        <div>
          <div style={{ fontSize: '32px', fontWeight: '600', marginBottom: '4px', color: 'var(--success-color)' }}>
            {(avgRM * 100).toFixed(1)}%
          </div>
          <div style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
            Avg Match
          </div>
        </div>
        {threeWayDemos > 0 && (
          <div>
            <div style={{ fontSize: '32px', fontWeight: '600', marginBottom: '4px' }}>
              {threeWayDemos}
            </div>
            <div style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
              3-Way Validated
            </div>
          </div>
        )}
      </div>

      {/* Demos */}
      <div style={{ marginBottom: '32px' }}>
        <h2 style={{ fontSize: '13px', fontWeight: '600', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '24px' }}>
          Demos
        </h2>
        <div style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fill, minmax(320px, 1fr))',
          gap: '16px'
        }}>
          {demos.map(demo => (
            <DemoCard key={demo.id} demo={demo} />
          ))}
        </div>
      </div>
    </div>
  );
}

export default Home;

