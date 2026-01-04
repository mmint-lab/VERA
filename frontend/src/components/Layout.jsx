import { Link } from 'react-router-dom';

function Layout({ children }) {
  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <header style={{
        padding: '16px 0',
        borderBottom: '1px solid rgba(255, 255, 255, 0.08)'
      }}>
        <div className="container" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <Link to="/" style={{ 
            textDecoration: 'none', 
            color: 'var(--text-primary)', 
            fontSize: '15px', 
            fontWeight: '600',
            letterSpacing: '-0.01em'
          }}>
            Replication Agent
          </Link>
          
          <nav style={{ display: 'flex', alignItems: 'center', gap: '32px' }}>
            <Link to="/" style={{ 
              textDecoration: 'none', 
              color: 'var(--text-secondary)', 
              fontSize: '14px',
              fontWeight: '400'
            }}>
              Demos
            </Link>
          </nav>
        </div>
      </header>

      <main style={{ flex: 1, padding: '48px 0' }}>
        {children}
      </main>

      <footer style={{
        padding: '24px 0',
        borderTop: '1px solid rgba(255, 255, 255, 0.08)',
        color: 'var(--text-tertiary)',
        fontSize: '12px'
      }}>
        <div className="container" style={{ textAlign: 'center' }}>
          <p>© 2025 Replication Agent</p>
        </div>
      </footer>
    </div>
  );
}

export default Layout;

