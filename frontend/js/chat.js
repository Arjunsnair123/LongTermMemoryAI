const chatBox = document.getElementById("chat-box");
const userInput = document.getElementById("user-input");
const sendButton = document.getElementById("send-button");
const clearButton = document.getElementById("clear-button");


// FastAPI backend URL
const API_URL = "http://localhost:8000/chat";


// Get current time
function getCurrentTime() {

    const now = new Date();

    return now.toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit"
    });
}


// Add message to chat
function addMessage(text, sender, isThinking = false) {

    const message = document.createElement("div");

    message.classList.add("message");

    if (sender === "user") {
        message.classList.add("user-message");
    } else {
        message.classList.add("bot-message");
    }


    if (isThinking) {
        message.classList.add("thinking");
    }


    const messageText = document.createElement("div");

    messageText.classList.add("message-text");

    messageText.textContent = text;


    const messageTime = document.createElement("span");

    messageTime.classList.add("message-time");

    messageTime.textContent = getCurrentTime();


    message.appendChild(messageText);

    message.appendChild(messageTime);

    chatBox.appendChild(message);


    // Scroll to newest message
    chatBox.scrollTop = chatBox.scrollHeight;


    return message;
}


// Send message to backend
async function sendMessage() {

    const message = userInput.value.trim();


    // Don't send empty messages
    if (message === "") {
        return;
    }


    // Show user's message
    addMessage(message, "user");


    // Clear input
    userInput.value = "";


    // Disable controls
    userInput.disabled = true;
    sendButton.disabled = true;


    // Show thinking message
    const thinkingMessage =
        addMessage("Thinking...", "bot", true);


    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                message: message
            })

        });


        // Check server response
        if (!response.ok) {

            throw new Error(
                `Server error: ${response.status}`
            );

        }


        const data = await response.json();


        // Remove thinking style
        thinkingMessage.classList.remove("thinking");


        // Display AI response
        thinkingMessage.querySelector(".message-text")
            .textContent =
            data.response || "No response received.";


        // Update timestamp
        thinkingMessage.querySelector(".message-time")
            .textContent = getCurrentTime();


    } catch (error) {

        console.error("Error:", error);


        thinkingMessage.classList.remove("thinking");


        thinkingMessage.querySelector(".message-text")
            .textContent =
            "Unable to connect to the AI server. Please make sure the backend is running.";


    }


    // Enable controls again
    userInput.disabled = false;
    sendButton.disabled = false;

    userInput.focus();
}


// Send button
sendButton.addEventListener("click", sendMessage);


// Press Enter to send
userInput.addEventListener("keydown", function(event) {

    // Enter without Shift = send
    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        sendMessage();
    }

});


// Clear chat
clearButton.addEventListener("click", function() {

    chatBox.innerHTML = "";

    addMessage(
        "Hello! I'm your AI assistant. How can I help you?",
        "bot"
    );

});


// Automatically resize textarea
userInput.addEventListener("input", function() {

    this.style.height = "auto";

    this.style.height =
        Math.min(this.scrollHeight, 120) + "px";

});