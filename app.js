// Your Firebase config
const firebaseConfig = {
    apiKey: "AIzaSyAs9mHs4SsxoaWWhOfK_38xdtuFFlph0jw",
    authDomain: "deepfake-e045a.firebaseapp.com",
    projectId: "deepfake-e045a",
    storageBucket: "deepfake-e045a.appspot.com",
    messagingSenderId: "753010301701",
    appId: "1:753010301701:web:dad1717d77b9389fec356c",
  };
  
  // Initialize Firebase
  firebase.initializeApp(firebaseConfig);
  const auth = firebase.auth();
  
  // Login with email/password
  function login() {
    const email = document.getElementById("email").value;
    const password = document.getElementById("password").value;
  
    auth.signInWithEmailAndPassword(email, password)
      .then(userCredential => {
        document.getElementById("status").innerText = "✅ Login successful: " + userCredential.user.email;
      })
      .catch(error => {
        document.getElementById("status").innerText = "❌ " + error.message;
      });
  }
  
  // Login with Google
  function googleLogin() {
    const provider = new firebase.auth.GoogleAuthProvider();
  
    auth.signInWithPopup(provider)
      .then(result => {
        document.getElementById("status").innerText = "✅ Google Login: " + result.user.displayName;
      })
      .catch(error => {
        document.getElementById("status").innerText = "❌ " + error.message;
      });
  }
  