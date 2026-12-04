import React from 'react';
import { NavLink } from 'react-router-dom';
import './Navbar.css';
import logo from './assets/smart_knee_logo.svg';

const Navbar = () => {
  return (
    <nav className="navbar">
      <div className="navbar-brand">
        <img src={logo} alt="Smart Knee AI Logo" className="brand-logo" />
        Smart Knee AI Copilot
      </div>
      <div className="navbar-links">
        <NavLink
          to="/"
          className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}
          end
        >
          AI Copilot
        </NavLink>

        <NavLink
          to="/transparency"
          className={({ isActive }) => (isActive ? 'nav-link active' : 'nav-link')}
        >
          About Project
        </NavLink>
      </div>
    </nav>
  );
};

export default Navbar;
